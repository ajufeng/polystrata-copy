# Strata Terminal: one-line installer for Windows (PowerShell 5.1 or newer).
#
#     irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
#
# What it does, in order (and nothing else):
#   1. finds out which computer this is (Windows, processor, graphics card);
#   2. fetches install-manifest.txt and the signed feed (strata-feed.json + .sig), verifies the feed's Ed25519 signature
#      against the pinned release public key BEFORE downloading or unpacking anything, downloads the Terminal archive and
#      checks its SHA-256 against the signed feed;
#   3. unpacks it into  %LOCALAPPDATA%\Strata\terminal\<version>  (no administrator rights);
#   4. runs `strata update --check` from the verified Terminal to enforce local anti-downgrade and feed policy checks; if
#      that fails it removes what it unpacked and stops;
#   5. adds  %LOCALAPPDATA%\Strata\terminal\current\bin  to your user PATH and prints:  Installed. Run: strata launch
#
# The engine and the model are not part of this: `strata launch` fetches the engine for your graphics card the first time you choose
# a model, from the same release folder, signed.
#
# <feed> is where the release folder is hosted: GitHub Releases of Niko1221/Strata (the "latest" release's files), built in as the default.
# Set $env:STRATA_FEED to another folder (a URL) to use that instead, for example a local test feed:  $env:STRATA_FEED='http://127.0.0.1:8099'; irm http://127.0.0.1:8099/install.ps1 | iex
# Optional: $env:STRATA_DATA_DIR (default %LOCALAPPDATA%\Strata), $env:STRATA_INSTALL_TEST_TRUST='1' (a test feed: trust only its
# test-trust.json for step 4), $env:STRATA_NO_PATH='1' (do not change the user PATH).
& {   # a child scope: `irm | iex` runs in the caller's scope, and this script's variables must not overwrite the caller's
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

# Pinned Ed25519 release feed public key (matches terminal/strata_control/update_keys.json).
$releaseKeyId = '5d1bc23abbeffd0d'
$releaseKeyPub = 'KjnXZB0T1r3dmBNot8h+c4rTicRtllg1LH9fUlTw4ZY='

# <ed25519-verify>
function Get-Ed25519KeyId([byte[]]$pub) {
    $sha256 = [Security.Cryptography.SHA256]::Create()
    try {
        $digest = $sha256.ComputeHash($pub)
        return ([BitConverter]::ToString($digest, 0, 8).Replace('-', '').ToLowerInvariant())
    }
    finally { $sha256.Dispose() }
}

function Verify-Ed25519([byte[]]$pub, [byte[]]$msg, [byte[]]$sig) {
    if ($null -eq $pub -or $null -eq $sig -or $pub.Length -ne 32 -or $sig.Length -ne 64) { return $false }
    try { Add-Type -AssemblyName System.Numerics -ErrorAction SilentlyContinue } catch { }
    $P   = [bigint]::Parse('57896044618658097711785492504343953926634992332820282019728792003956564819949')
    $Pm2 = [bigint]::Parse('57896044618658097711785492504343953926634992332820282019728792003956564819947')
    $P38 = [bigint]::Parse('7237005577332262213973186563042994240829374041602535252466099000494570602494')
    $L   = [bigint]::Parse('7237005577332262213973186563042994240857116359379907606001950938285454250989')
    $D   = [bigint]::Parse('37095705934669439343138083508754565189542113879843219016388785533085940283555')
    $I   = [bigint]::Parse('19681161376707505956807079304988542015446066515923890162744021073123829784752')
    $G   = @(
        [bigint]::Parse('15112221349535400772501151409588531511454012693041857206046113283949847762202'),
        [bigint]::Parse('46316835694926478169428394003475163141307993866256225615783033603165251855960'),
        [bigint]::One,
        [bigint]::Parse('46827403850823179245072216630277197565144205554125654976674165829533817101731')
    )
    $two = [bigint]2
    $modP = {
        param([bigint]$x)
        $r = $x % $P
        if ($r.Sign -lt 0) { $r += $P }
        return $r
    }
    $fromLE = {
        param([byte[]]$b, [int]$offset, [int]$count)
        $buf = New-Object byte[] ($count + 1)
        [Array]::Copy($b, $offset, $buf, 0, $count)
        return (New-Object System.Numerics.BigInteger (,$buf))
    }
    $decompress = {
        param([byte[]]$b, [int]$offset)
        $buf = New-Object byte[] 33
        [Array]::Copy($b, $offset, $buf, 0, 32)
        $sign = if (($buf[31] -band 0x80) -ne 0) { 1 } else { 0 }
        $buf[31] = [byte]($buf[31] -band 0x7F)
        $y = New-Object System.Numerics.BigInteger (,$buf)
        if ($y -ge $P) { return $null }
        $y2 = & $modP ($y * $y)
        $u = & $modP ($y2 - [bigint]::One)
        $v = & $modP ($D * $y2 + [bigint]::One)
        $xx = & $modP ($u * [bigint]::ModPow($v, $Pm2, $P))
        $x = [bigint]::ModPow($xx, $P38, $P)
        if ((& $modP ($x * $x - $xx)) -ne [bigint]::Zero) { $x = & $modP ($x * $I) }
        if ((& $modP ($x * $x - $xx)) -ne [bigint]::Zero) { return $null }
        if ($x -eq [bigint]::Zero -and $sign -eq 1) { return $null }
        $xOdd = if ($x.IsEven) { 0 } else { 1 }
        if ($xOdd -ne $sign) { $x = $P - $x }
        return @($x, $y, [bigint]::One, (& $modP ($x * $y)))
    }
    $ptAdd = {
        param($a, $b)
        $a1 = & $modP (($a[1] - $a[0]) * ($b[1] - $b[0]))
        $b1 = & $modP (($a[1] + $a[0]) * ($b[1] + $b[0]))
        $c1 = & $modP ($two * $a[3] * $b[3] * $D)
        $d1 = & $modP ($two * $a[2] * $b[2])
        $e = & $modP ($b1 - $a1)
        $f = & $modP ($d1 - $c1)
        $g = & $modP ($d1 + $c1)
        $h = & $modP ($b1 + $a1)
        return @((& $modP ($e * $f)), (& $modP ($g * $h)), (& $modP ($f * $g)), (& $modP ($e * $h)))
    }
    $ptMul = {
        param([bigint]$scalar, $pt)
        $res = @([bigint]::Zero, [bigint]::One, [bigint]::One, [bigint]::Zero)
        $cur = $pt
        while ($scalar.Sign -gt 0) {
            if (-not $scalar.IsEven) { $res = & $ptAdd $res $cur }
            $cur = & $ptAdd $cur $cur
            $scalar = [bigint]::Divide($scalar, $two)
        }
        return $res
    }
    $ptA = & $decompress $pub 0
    $ptR = & $decompress $sig 0
    if ($null -eq $ptA -or $null -eq $ptR) { return $false }
    $s = & $fromLE $sig 32 32
    if ($s -ge $L) { return $false }
    $sha512 = [Security.Cryptography.SHA512]::Create()
    try {
        $ms = New-Object IO.MemoryStream
        try {
            $ms.Write($sig, 0, 32)
            $ms.Write($pub, 0, 32)
            if ($msg.Length -gt 0) { $ms.Write($msg, 0, $msg.Length) }
            $hash = $sha512.ComputeHash($ms.ToArray())
        }
        finally { $ms.Dispose() }
    }
    finally { $sha512.Dispose() }
    $h = (& $fromLE $hash 0 64) % $L
    if ($h.Sign -lt 0) { $h += $L }
    $lhs = & $ptMul $s $G
    $rhs = & $ptAdd $ptR (& $ptMul $h $ptA)
    $eqX = (& $modP ($lhs[0] * $rhs[2] - $rhs[0] * $lhs[2])) -eq [bigint]::Zero
    $eqY = (& $modP ($lhs[1] * $rhs[2] - $rhs[1] * $lhs[2])) -eq [bigint]::Zero
    return ($eqX -and $eqY)
}
# </ed25519-verify>

function Verify-SignedFeed([string]$feedPath, [string]$sigPath, [string]$plat, [string]$ver, [string]$relUrl, [string]$wantSha, [long]$wantSize, [string]$extraKeysPath) {
    $trusted = @{}
    $relPub = [Convert]::FromBase64String($releaseKeyPub)
    if ($relPub.Length -ne 32 -or (Get-Ed25519KeyId $relPub) -ne $releaseKeyId) {
        Die 'internal error: pinned release key is invalid.'
    }
    $trusted[$releaseKeyId] = $relPub
    if ($extraKeysPath) {
        try {
            $rawKeys = [IO.File]::ReadAllText($extraKeysPath, [Text.Encoding]::UTF8).TrimStart([char]0xFEFF)
            $parsedKeys = $rawKeys | ConvertFrom-Json
        }
        catch { Die "trusted key file cannot be read ($($_.Exception.Message)). Nothing was installed." }
        $entries = if ($parsedKeys -is [System.Collections.IEnumerable] -and -not ($parsedKeys -is [string]) -and -not ($parsedKeys.PSObject.Properties['keys'])) { @($parsedKeys) } else { @($parsedKeys.keys) }
        if ($entries.Count -eq 0) { Die 'trusted key file has no list of keys. Nothing was installed.' }
        foreach ($entry in $entries) {
            if ($null -eq $entry -or $entry.alg -ne 'ed25519') { Die 'trusted key entry must have alg ed25519. Nothing was installed.' }
            try { $pub = [Convert]::FromBase64String([string]$entry.public) }
            catch { Die 'trusted key entry has invalid base64 public key. Nothing was installed.' }
            if ($pub.Length -ne 32 -or [string]$entry.key_id -ne (Get-Ed25519KeyId $pub)) {
                Die 'trusted key entry key_id does not match public key. Nothing was installed.'
            }
            $trusted[[string]$entry.key_id] = $pub
        }
    }
    $payload = [IO.File]::ReadAllBytes($feedPath)
    try {
        $sigText = [IO.File]::ReadAllText($sigPath, [Text.Encoding]::UTF8).TrimStart([char]0xFEFF)
        $sigObj = $sigText | ConvertFrom-Json
    }
    catch { Die 'the update feed signature file is not valid JSON. Nothing was installed.' }
    if ($null -eq $sigObj -or $sigObj.alg -ne 'ed25519') { Die 'the feed signature is not an ed25519 signature. Nothing was installed.' }
    $kid = [string]$sigObj.key_id
    if (-not $trusted.ContainsKey($kid)) { Die "the feed signature was made by an untrusted key ('$kid'). Nothing was installed." }
    try { $sigRaw = [Convert]::FromBase64String([string]$sigObj.value) }
    catch { Die 'the feed signature value is not valid base64. Nothing was installed.' }
    if ($sigRaw.Length -ne 64 -or -not (Verify-Ed25519 $trusted[$kid] $payload $sigRaw)) {
        Die 'the feed signature does not match the signed feed. Nothing was installed.'
    }
    try {
        $feedObj = ([Text.Encoding]::UTF8.GetString($payload).TrimStart([char]0xFEFF)) | ConvertFrom-Json
    }
    catch { Die 'the signed feed is not valid JSON. Nothing was installed.' }
    if ($null -eq $feedObj -or [int]$feedObj.schema_version -ne 1) { Die 'the signed feed has an unsupported schema_version. Nothing was installed.' }
    if ($null -eq $feedObj.control -or [string]$feedObj.control.version -ne $ver) {
        Die 'the signed feed does not match the version in install-manifest.txt. Nothing was installed.'
    }
    $matched = $false
    foreach ($pkg in @($feedObj.control.packages)) {
        if ($null -eq $pkg) { continue }
        if ([string]$pkg.platform -eq $plat -and [string]$pkg.format -eq 'zip' -and [string]$pkg.url -eq $relUrl -and ([string]$pkg.sha256).ToLowerInvariant() -eq $wantSha -and [long]$pkg.size -eq $wantSize) {
            $matched = $true
            break
        }
    }
    if (-not $matched) { Die "install-manifest.txt does not match the signed feed entry for $plat. Nothing was installed." }
}

function Die([string]$msg) { [Console]::Error.WriteLine("strata installer: $msg"); throw "strata installer stopped" }

# <feed-url-guard>
function Assert-SafeFeedUrl([string]$url) {
    if ([string]::IsNullOrWhiteSpace($url) -or $url -match '[\s\x00-\x1F]') {
        Die "refusing unsafe STRATA_FEED URL ($url): only https:// URLs (or http:// on loopback 127.0.0.1, localhost, [::1]) are allowed. Nothing was installed."
    }
    $uri = $null
    if (-not [Uri]::TryCreate($url, [UriKind]::Absolute, [ref]$uri) -or $null -eq $uri) {
        Die "refusing unsafe STRATA_FEED URL ($url): only https:// URLs (or http:// on loopback 127.0.0.1, localhost, [::1]) are allowed. Nothing was installed."
    }
    if (-not [string]::IsNullOrEmpty($uri.UserInfo) -or -not [string]::IsNullOrEmpty($uri.Query) -or -not [string]::IsNullOrEmpty($uri.Fragment)) {
        Die "refusing unsafe STRATA_FEED URL ($url): only https:// URLs (or http:// on loopback 127.0.0.1, localhost, [::1]) are allowed. Nothing was installed."
    }
    $scheme = $uri.Scheme.ToLowerInvariant()
    if ($scheme -eq 'https') {
        if ([string]::IsNullOrEmpty($uri.Host) -or $url -notmatch '(?i)^https://[^/@?#\s]+(/.*)?$') {
            Die "refusing unsafe STRATA_FEED URL ($url): only https:// URLs (or http:// on loopback 127.0.0.1, localhost, [::1]) are allowed. Nothing was installed."
        }
        return
    }
    if ($scheme -eq 'http') {
        $h = $uri.Host.ToLowerInvariant()
        $loopback = ($h -eq '127.0.0.1' -or $h -eq 'localhost' -or $h -eq '::1' -or $h -eq '[::1]')
        if (-not $loopback -or $url -notmatch '(?i)^http://(127\.0\.0\.1|localhost|\[::1\])(:[0-9]+)?(/.*)?$') {
            Die "refusing unsafe STRATA_FEED URL ($url): plaintext http:// is allowed only for loopback hosts (127.0.0.1, localhost, [::1]); use https://. Nothing was installed."
        }
        return
    }
    Die "refusing unsafe STRATA_FEED URL ($url): only https:// URLs (or http:// on loopback 127.0.0.1, localhost, [::1]) are allowed. Nothing was installed."
}
# </feed-url-guard>

# <cmd-shim-guard>
function Assert-SafeBatchPath([string]$path) {
    if ([string]::IsNullOrEmpty($path) -or $path -match '["%!&|<>^;\r\n]') {
        throw "install path contains unsafe batch metacharacters ($path)"
    }
}

function Write-FallbackLauncher([string]$currentDir, [string]$destDir) {
    Assert-SafeBatchPath $destDir
    $target = Join-Path $destDir 'bin\strata.cmd'
    Assert-SafeBatchPath $target
    if (Test-Path $currentDir) { Remove-Item -Recurse -Force $currentDir -ErrorAction SilentlyContinue }
    New-Item -ItemType Directory -Force -Path (Join-Path $currentDir 'bin') | Out-Null
    Set-Content -Encoding Ascii -Path (Join-Path $currentDir 'bin\strata.cmd') -Value @('@echo off', ('"' + $target + '" %*'))
    Set-Content -Encoding Ascii -Path (Join-Path $currentDir 'current.txt') -Value $destDir
}
# </cmd-shim-guard>
# older Windows 10 builds offer only TLS 1.0/1.1 to Windows PowerShell 5.1, and GitHub accepts only 1.2; a company proxy may want the Windows sign-in
try { [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12 } catch { }
try { if ([Net.WebRequest]::DefaultWebProxy) { [Net.WebRequest]::DefaultWebProxy.Credentials = [Net.CredentialCache]::DefaultNetworkCredentials } } catch { }

$feed = if ($env:STRATA_FEED) { $env:STRATA_FEED } else { 'https://github.com/Niko1221/Strata/releases/latest/download' }
$feed = $feed.TrimEnd('/')
$feedHost = try { ([Uri]$feed).Host } catch { '' }
if (-not $feedHost) { $feedHost = $feed }

# The network rule (strata_control/netpolicy.py): a server that does not answer is given up after 15 s and one more try; once it answers,
# the download stops only when no byte comes for 60 s (no total cap: a slow line that works is never cut). A refused connection or no DNS
# answer fails at once. HttpWebRequest works the same in Windows PowerShell 5.1 and PowerShell 7 and never shows a sign-in dialog.
function Fetch([string]$url, [string]$out) {
    for ($try = 1; ; $try++) {
        try {
            $req = [Net.WebRequest]::Create($url)
            $req.Timeout = 15000                                   # the connection, TLS and the server's answer (its headers)
            if ($req -is [Net.HttpWebRequest]) {
                $req.ReadWriteTimeout = 60000                      # no byte for 60 s ends the download
                $req.UserAgent = 'strata-installer'
                if ([Net.WebRequest]::DefaultWebProxy) { $req.Proxy = [Net.WebRequest]::DefaultWebProxy }   # with the Windows sign-in (set above)
            }
            $resp = $req.GetResponse()
            try {
                if ($url -match '(?i)^https://' -and $resp.ResponseUri -and $resp.ResponseUri.Scheme -ine 'https') {
                    throw "refusing redirect downgrade from https:// to $($resp.ResponseUri.Scheme)://"
                }
                $in = $resp.GetResponseStream()
                $fs = [IO.File]::Create($out)
                try {
                    $buf = New-Object byte[] 1048576
                    while (($n = $in.Read($buf, 0, $buf.Length)) -gt 0) { $fs.Write($buf, 0, $n) }
                }
                finally { $fs.Dispose(); $in.Dispose() }
            }
            finally { $resp.Dispose() }
            return
        }
        catch {
            $e = $_.Exception
            $timedOut = $false
            while ($e) {
                if (($e -is [Net.WebException] -and $e.Status -eq [Net.WebExceptionStatus]::Timeout) -or ($e -is [TimeoutException]) -or
                    ($e -is [IO.IOException] -and $e.Message -match 'timed out|time out|timeout')) { $timedOut = $true }
                $e = $e.InnerException
            }
            if ($try -lt 2 -and $timedOut) { Start-Sleep -Seconds 2; continue }   # one more try, only after a timeout
            throw
        }
    }
}
# <path-step>
# Adds $dir to the user PATH and changes nothing else in it: the value is read as it is stored ("%USERPROFILE%\..." entries are not expanded,
# a trailing ";" stays) and written back with the type it had (REG_EXPAND_SZ stays REG_EXPAND_SZ). [Environment]::GetEnvironmentVariable
# expands the %VAR% entries and SetEnvironmentVariable stores the result as a plain string, which flattened them. $sub is only for tests.
function Add-ToUserPath([string]$dir, [string]$sub = 'Environment') {
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey($sub, $true)
    if (-not $key) { $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey($sub) }
    try {
        $raw = $key.GetValue('Path', $null, [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
        $kind = if ($null -ne $raw) { $key.GetValueKind('Path') } else { [Microsoft.Win32.RegistryValueKind]::ExpandString }
        if ($null -eq $raw) { $raw = '' }
        $want = $dir.TrimEnd('\')
        foreach ($entry in ($raw -split ';')) {
            $e = $entry.Trim().Trim('"')
            if ($e -and [Environment]::ExpandEnvironmentVariables($e).TrimEnd('\') -ieq $want) { return $false }
        }
        $new = if ($raw.Trim() -eq '') { $dir } elseif ($raw.EndsWith(';')) { $raw + $dir } else { $raw + ';' + $dir }
        $key.SetValue('Path', $new, $kind)
    }
    finally { $key.Close() }
    if ($sub -eq 'Environment') {
        # tell running programs (Explorer, new terminals) that the environment changed, as SetEnvironmentVariable does
        try { [Environment]::SetEnvironmentVariable('StrataInstallNotify', '1', 'User'); [Environment]::SetEnvironmentVariable('StrataInstallNotify', $null, 'User') } catch { }
    }
    return $true
}
# </path-step>
if (-not $feed) {
    Die 'this installer does not know where the Strata release folder is. Set $env:STRATA_FEED to its address and run it again, for example: $env:STRATA_FEED=''https://example.org/strata'''
}
Assert-SafeFeedUrl $feed
if ([Environment]::OSVersion.Platform -ne 'Win32NT') { Die 'this is the Windows installer; on Linux or macOS use install.sh.' }
$arch = $env:PROCESSOR_ARCHITEW6432; if (-not $arch) { $arch = $env:PROCESSOR_ARCHITECTURE }
if ($arch -ne 'AMD64') { Die "this computer ($arch) is a Windows on ARM PC. Strata needs an NVIDIA or AMD graphics card and has no engine for ARM processors, so it could not run a model here. Run this installer on a Windows PC with an Intel or AMD processor (x64) and one of those cards." }
$platform = 'windows-x86_64'
$gpu = ''
# a discrete card is named before a built-in one (a Ryzen's "AMD Radeon(TM) Graphics" is listed first on many PCs); this line is only for the person to read
try { $cards = @(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -notmatch 'Basic|Remote' }); $gpu = ($cards | Sort-Object @{ Expression = { if ($_.Name -match 'NVIDIA|GeForce|RTX|GTX|Quadro|Radeon (RX|PRO|AI)|Arc|Instinct') { 0 } elseif ($_.Name -match '8060S|8050S|8040S|890M|880M|780M') { 1 } else { 2 } } } | Select-Object -First 1 -ExpandProperty Name) } catch { }
Write-Host 'Strata Terminal installer'
Write-Host "  This computer: Windows $arch ($platform)$(if ($gpu) { ", graphics: $gpu" })"
Write-Host "  Release folder: $feed"

if (-not $env:STRATA_DATA_DIR -and -not $env:LOCALAPPDATA) { Die 'Windows did not say where your user folder is. Set $env:STRATA_DATA_DIR to a folder you own, for example $env:STRATA_DATA_DIR=''C:\Strata'', and run this again.' }
$data = if ($env:STRATA_DATA_DIR) { $env:STRATA_DATA_DIR } else { Join-Path $env:LOCALAPPDATA 'Strata' }
$work = Join-Path ([IO.Path]::GetTempPath()) ("strata-install-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $work | Out-Null
try {
    try { Fetch "$feed/install-manifest.txt" (Join-Path $work 'manifest.txt') }
    catch {
        [Console]::Error.WriteLine("    $($_.Exception.Message)")   # the reason, as curl prints its own
        Die "$feedHost did not answer (or this computer is offline), so the installer could not start. Check that this computer can open https://$feedHost, then run the same line again. Nothing was installed. If this PC is behind a company proxy or firewall, ask for the release folder to be allowed."
    }
    $line = Get-Content (Join-Path $work 'manifest.txt') | Where-Object { $_ -match "^$platform\s" } | Select-Object -First 1
    if (-not $line) { Die "this release has no Terminal for $platform." }
    $f = @($line.Trim() -split '\s+')
    if ($f.Count -ne 5 -or $f[0] -ne $platform) { Die "install-manifest.txt has a malformed entry for $platform. Nothing was installed." }
    $version, $rel, $want, $sizeText = $f[1], $f[2], $f[3].ToLowerInvariant(), $f[4]
    if ([string]::IsNullOrEmpty($version) -or $version -notmatch '^[0-9A-Za-z][0-9A-Za-z._-]*$' -or $version.Contains('..') -or $version.Contains('/') -or $version.Contains('\')) {
        Die "install-manifest.txt names an invalid version ($version). Nothing was installed."
    }
    if ([string]::IsNullOrEmpty($rel) -or $rel -match '\s|://' -or $rel.StartsWith('/') -or $rel.Contains('\') -or (($rel -split '/') -contains '..') -or $rel.Contains('//') -or $rel -notmatch '^[A-Za-z0-9._/@%+-]+$') {
        Die "install-manifest.txt names an invalid archive path ($rel). Nothing was installed."
    }
    if ($want -notmatch '^[0-9a-f]{64}$') { Die 'install-manifest.txt has an invalid SHA-256 checksum. Nothing was installed.' }
    if ($sizeText -notmatch '^[0-9]+$') { Die 'install-manifest.txt has an invalid archive size. Nothing was installed.' }
    $size = [long]$sizeText

    if ($env:STRATA_INSTALL_TEST_TRUST -eq '1') {
        $trust = Join-Path $work 'test-trust.json'
        try { Fetch "$feed/test-trust.json" $trust } catch { Die 'the test feed has no test-trust.json' }
        $env:STRATA_UPDATE_TRUSTED_KEYS = $trust
    }
    Write-Host "Checking the release's signature..."
    $feedJson = Join-Path $work 'strata-feed.json'
    $feedSig = Join-Path $work 'strata-feed.json.sig'
    try { Fetch "$feed/strata-feed.json" $feedJson } catch { Die 'the release folder has no signed feed (strata-feed.json), so nothing was installed.' }
    try { Fetch "$feed/strata-feed.json.sig" $feedSig } catch { Die 'the release folder has no feed signature (strata-feed.json.sig), so nothing was installed.' }
    Verify-SignedFeed $feedJson $feedSig $platform $version $rel $want $size $env:STRATA_UPDATE_TRUSTED_KEYS

    Write-Host "  Terminal $version ($([math]::Round([double]$size / 1MB)) MB)"
    Write-Host 'Downloading...'
    $zip = Join-Path $work 'terminal.zip'
    try { Fetch "$feed/$rel" $zip }
    catch {
        [Console]::Error.WriteLine("    $($_.Exception.Message)")
        Die "the download stopped: $feedHost did not answer, or no data came for 60 seconds. Run the same line again; nothing was installed."
    }
    $got = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLowerInvariant()
    if ($got -ne $want) { Die "the download does not match the release's checksum (got $got, wanted $want). It was not installed; try again." }
    Write-Host '  Checksum ok.'

    $terminalDir = Join-Path $data 'terminal'
    New-Item -ItemType Directory -Force -Path $terminalDir | Out-Null
    $terminalRoot = [IO.Path]::GetFullPath($terminalDir).TrimEnd('\', '/')
    $dest = [IO.Path]::GetFullPath((Join-Path $terminalRoot $version))
    if ([IO.Path]::GetDirectoryName($dest).TrimEnd('\', '/') -ine $terminalRoot) {
        Die "refusing unsafe install destination ($dest). Nothing was installed."
    }
    $incoming = "$dest.incoming"
    if (Test-Path $incoming) { Remove-Item -Recurse -Force $incoming }
    $tooLong = 'If it says a path is too long, set $env:STRATA_DATA_DIR to a short folder such as C:\Strata and run this again; otherwise check the free disk space.'
    try {
        # tar.exe (Windows 10 1803 and later) handles long paths; Expand-Archive in Windows PowerShell 5.1 does not.
        # tar.exe receives its arguments through the ANSI/OEM code page, so a folder with an accented letter in its name turns into one with a question mark and the
        # unpack fails (A04). It is therefore started with ASCII-only, relative arguments from inside the data folder (PowerShell's own cmdlets are Unicode-safe),
        # unpacks into a folder with an ASCII name, and that folder is renamed to $incoming.
        # Windows' own bsdtar first: a GNU tar from Git for Windows or MSYS earlier on the PATH cannot read a zip
        $tar = Get-Command (Join-Path $env:SystemRoot 'System32\tar.exe') -ErrorAction SilentlyContinue
        if (-not $tar) { $tar = Get-Command tar.exe -ErrorAction SilentlyContinue }
        if ($tar) {
            $tag = 'u' + [Guid]::NewGuid().ToString('N').Substring(0, 6)
            Push-Location -LiteralPath $terminalDir
            try {
                Copy-Item -LiteralPath $zip -Destination "$tag.zip"
                New-Item -ItemType Directory -Path $tag | Out-Null
                $tarOut = & $tar.Source -xf "$tag.zip" -C $tag 2>&1 | Out-String
                if ($LASTEXITCODE -ne 0) { throw $tarOut.Trim() }
            }
            finally {
                Remove-Item -Force -ErrorAction SilentlyContinue -LiteralPath "$tag.zip"
                Pop-Location
            }
            Move-Item -LiteralPath (Join-Path $terminalDir $tag) -Destination $incoming
            Remove-Item -Recurse -Force -ErrorAction SilentlyContinue -LiteralPath (Join-Path $terminalDir $tag)
        } else { Expand-Archive -LiteralPath $zip -DestinationPath $incoming -Force }
    }
    catch { Remove-Item -Recurse -Force $incoming -ErrorAction SilentlyContinue; Die "the archive could not be unpacked ($($_.Exception.Message)). $tooLong Nothing was installed." }
    # the archive of a release folder is rooted at the bundle itself (control package) or in one folder (terminal archive)
    if (-not (Test-Path (Join-Path $incoming 'bin\strata.cmd'))) {
        $inner = Get-ChildItem $incoming -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'bin\strata.cmd') } | Select-Object -First 1
        if (-not $inner) { Remove-Item -Recurse -Force $incoming; Die 'the archive does not look like a Strata Terminal.' }
        $moved = "$dest.moved"; Move-Item $inner.FullName $moved; Remove-Item -Recurse -Force $incoming; Move-Item $moved $incoming
    }

    $strata = Join-Path $incoming 'bin\strata.cmd'
    $prevEap = $ErrorActionPreference; $ErrorActionPreference = 'Continue'      # a native program's stderr note must not stop the script
    $out = & $strata update --check --no-engine --feed $feed 2>&1 | Out-String
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($code -ne 0) {
        ($out -split "`r?`n" | Where-Object { $_.Trim() } | ForEach-Object { "    $_" }) | ForEach-Object { [Console]::Error.WriteLine($_) }
        Remove-Item -Recurse -Force $incoming
        Die "the release folder's signed feed could not be verified, so nothing was installed. The reason is printed above; if it names a newer feed already accepted here, use the newest release folder, or follow the step it gives. If you trust this source and see no such reason, ask its owner to publish a signed feed."
    }
    Write-Host '  Signature ok.'

    if (Test-Path $dest) {
        try { Remove-Item -Recurse -Force $dest }
        catch { Remove-Item -Recurse -Force $incoming -ErrorAction SilentlyContinue; Die "Strata $version is already installed and a program is using it (a Strata window or server is running). Close it (run: strata launch --stop), then run this again. Nothing was changed." }
    }
    Move-Item $incoming $dest
    $current = Join-Path $data 'terminal\current'
    if (($current -match '["%!&|<>^;\r\n]') -or ($dest -match '["%!&|<>^;\r\n]')) {
        Die "refusing unsafe install path containing batch metacharacters ($dest). Nothing was changed."
    }
    if (Test-Path $current) { cmd /c rmdir "$current" | Out-Null }
    cmd /c mklink /J "$current" "$dest" | Out-Null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path (Join-Path $current 'bin\strata.cmd'))) {
        # a drive that cannot hold a junction (not NTFS) or a policy that forbids it: a small launcher in its place does the same job
        try {
            Write-FallbackLauncher $current $dest
            Write-Host '  (this drive could not make a link, so a small launcher was used instead)'
        }
        catch { Die "Strata was unpacked but its start command could not be set up ($($_.Exception.Message)). Run it directly: $dest\bin\strata.cmd" }
    }
    $bin = Join-Path $current 'bin'
    if ($env:STRATA_NO_PATH -ne '1') {
        try { [void](Add-ToUserPath $bin) }
        catch { Write-Host "  (your user PATH could not be changed: $($_.Exception.Message). Run $bin\strata.cmd, or add that folder to PATH yourself.)" }
        $env:Path = "$env:Path;$bin"
    }
    Write-Host 'Installed. Run: strata launch'
    if ($env:STRATA_NO_PATH -eq '1') { Write-Host "  (the program is $bin\strata.cmd)" }
    else { Write-Host '  (open a new terminal window if the command is not found yet)' }
}
finally {
    Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}
}
