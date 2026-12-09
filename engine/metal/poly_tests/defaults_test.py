"""Check effective Metal defaults and overrides with generated GGUFs, not real weights."""
import os
from pathlib import Path
import subprocess
import sys

exe, directory = sys.argv[1:]
directory = Path(directory)


def run(model, *options, expected=None, error=None, env_overrides=None, stderr_contains=None, stderr_absent=None):
    env = os.environ.copy()
    env.pop('STRATA_METAL_WHOLE_CHUNK', None)
    env.pop('STRATA_METAL_ICB', None)
    if env_overrides:
        env.update(env_overrides)
    result = subprocess.run([exe, '--model', str(directory / model), '--tokens', '1,2,3,4,5',
                             '--max-new', '4', '--max-context', '128', '--prompt-batch', '32',
                             '--threads', '2', '--no-draft', *options],
                            capture_output=True, text=True, timeout=60, env=env)
    if error:
        assert result.returncode != 0 and error in result.stderr, result.stderr
    else:
        assert result.returncode == 0, result.stderr
        if expected is not None:
            assert f'Metal {expected}' in result.stderr, result.stderr
        if stderr_contains is not None:
            assert stderr_contains in result.stderr, result.stderr
        if stderr_absent is not None:
            assert stderr_absent not in result.stderr, result.stderr
    return result.stdout


for arch in ('lfm', 'qwen35moe', 'qwen35moe-fp16', 'gemma4', 'glm5-next', 'deepseek4', 'inkling2'):
    model = f'tiny-{arch}.gguf'
    kv = 'q8_0' if arch == 'qwen35moe' else 'fp16'
    expected = f'optimize=on memory=balanced kv={kv}'
    default = run(model, expected=expected, stderr_absent='STRATA_METAL_WHOLE_CHUNK')
    explicit = run(model, '--metal-optimize', '--metal-memory', 'balanced', '--kv', kv, expected=expected)
    assert default == explicit, (arch, default, explicit)

# Inkling 2 explicit KV formats: exercises kv_fmt_name() for fp8, q8_0, and q4_0 on the Metal stderr line.
for kv in ('fp8', 'q8_0', 'q4_0'):
    got_kv = run('tiny-inkling2.gguf', '--kv', kv, expected=f'optimize=on memory=balanced kv={kv}')
    explicit_kv = run('tiny-inkling2.gguf', '--metal-optimize', '--metal-memory', 'balanced', '--kv', kv,
                      expected=f'optimize=on memory=balanced kv={kv}')
    assert got_kv == explicit_kv, ('inkling2', kv, got_kv, explicit_kv)

# Opt-in STRATA_METAL_WHOLE_CHUNK: 0 is silent & identical; 1 and 2 split full-VRAM graphs with identical tokens;
# invalid values warn and fall back cleanly to the default path. Use --metal-memory legacy so full-VRAM whole-pass
# recording runs unconditionally even on low-free-RAM hosts.
for arch in ('lfm', 'qwen35moe', 'glm5-next', 'deepseek4'):
    model = f'tiny-{arch}.gguf'
    base = run(model, '--metal-memory', 'legacy', stderr_absent='STRATA_METAL_WHOLE_CHUNK')
    zero = run(model, '--metal-memory', 'legacy', env_overrides={'STRATA_METAL_WHOLE_CHUNK': '0'},
               stderr_absent='STRATA_METAL_WHOLE_CHUNK')
    assert zero == base, (arch, '0', zero, base)
    for chunk in (1, 2):
        got = run(model, '--metal-memory', 'legacy', env_overrides={'STRATA_METAL_WHOLE_CHUNK': str(chunk)},
                  stderr_contains=f'STRATA_METAL_WHOLE_CHUNK={chunk} (splitting full-VRAM Metal graphs every {chunk} layer runs)')
        assert got == base, (arch, chunk, got, base)

# Synthetic looped Inkling 2 (4 layers, loop 1..3 x2 = 6 layer runs): verify STRATA_METAL_WHOLE_CHUNK=0,1,2,3
# matches baseline across ICB default & STRATA_METAL_ICB=0, balanced & legacy memory, and --kv fp8.
for mem in ('balanced', 'legacy'):
    for kv in ('fp16', 'fp8'):
        ink_base = run('tiny-inkling2.gguf', '--metal-memory', mem, '--kv', kv,
                       expected=f'optimize=on memory={mem} kv={kv}', stderr_absent='STRATA_METAL_WHOLE_CHUNK')
        for icb_env in ({}, {'STRATA_METAL_ICB': '0'}):
            zero = run('tiny-inkling2.gguf', '--metal-memory', mem, '--kv', kv,
                       env_overrides={**icb_env, 'STRATA_METAL_WHOLE_CHUNK': '0'},
                       stderr_absent='STRATA_METAL_WHOLE_CHUNK')
            assert zero == ink_base, ('inkling2', mem, kv, icb_env, '0', zero, ink_base)
            for chunk in (1, 2, 3):
                got = run('tiny-inkling2.gguf', '--metal-memory', mem, '--kv', kv,
                          env_overrides={**icb_env, 'STRATA_METAL_WHOLE_CHUNK': str(chunk)},
                          stderr_contains=f'STRATA_METAL_WHOLE_CHUNK={chunk} (splitting full-VRAM Metal graphs every {chunk} layer runs)')
                assert got == ink_base, ('inkling2', mem, kv, icb_env, chunk, got, ink_base)

# Multi-token windowed (n > 1) coverage on synthetic looped Inkling 2 (--metal-memory legacy --window 4):
# exercises Inkling2::tail_rows(n > 1) pending_aconv_/pending_fconv_ + snap_bits_ across split chunks & ICB=0.
ink_win_base = run('tiny-inkling2.gguf', '--metal-memory', 'legacy', '--max-new', '12', '--window', '4',
                   stderr_contains='guessed tokens right', stderr_absent='STRATA_METAL_WHOLE_CHUNK')
ink_win_ref = run('tiny-inkling2.gguf', '--metal-memory', 'legacy', '--max-new', '12', '--window', '1',
                  stderr_absent='STRATA_METAL_WHOLE_CHUNK')
assert ink_win_base == ink_win_ref, ('inkling2 window=4 vs window=1', ink_win_base, ink_win_ref)
for icb_env in ({}, {'STRATA_METAL_ICB': '0'}):
    for chunk in (0, 1, 2, 3):
        got = run('tiny-inkling2.gguf', '--metal-memory', 'legacy', '--max-new', '12', '--window', '4',
                  env_overrides={**icb_env, 'STRATA_METAL_WHOLE_CHUNK': str(chunk)},
                  stderr_contains='guessed tokens right')
        assert got == ink_win_base, ('inkling2 window=4', icb_env, chunk, got, ink_win_base)

# Verify STRATA_METAL_ICB=0 + STRATA_METAL_WHOLE_CHUNK=2 on tiny-qwen35moe as well (full-VRAM legacy).
base_qwen = run('tiny-qwen35moe.gguf', '--metal-memory', 'legacy')
got_qwen_noicb = run('tiny-qwen35moe.gguf', '--metal-memory', 'legacy',
                     env_overrides={'STRATA_METAL_ICB': '0', 'STRATA_METAL_WHOLE_CHUNK': '2'},
                     stderr_contains='STRATA_METAL_WHOLE_CHUNK=2 (splitting full-VRAM Metal graphs every 2 layer runs)')
assert got_qwen_noicb == base_qwen, ('qwen35moe noicb chunk=2', got_qwen_noicb, base_qwen)

for bad in ('-1', 'abc', '99999', '2x'):
    got = run('tiny-qwen35moe.gguf', '--metal-memory', 'legacy', env_overrides={'STRATA_METAL_WHOLE_CHUNK': bad},
              stderr_contains=f'ignoring invalid STRATA_METAL_WHOLE_CHUNK={bad}')
    assert got == base_qwen, (bad, got, base_qwen)

# Non-GPU host file path containing a fatal GPU phrase ("device lost") must exit 1 with plain ERR, never exit 3 / fatal GPU error.
missing_proc = subprocess.run([exe, '--model', '/nonexistent/device lost/m.gguf', '--serve'],
                              capture_output=True, text=True, timeout=60)
assert missing_proc.returncode == 1, (missing_proc.returncode, missing_proc.stdout, missing_proc.stderr)
assert 'ERR fatal GPU error:' not in missing_proc.stdout, missing_proc.stdout
assert 'ERR cannot open /nonexistent/device lost/m.gguf' in missing_proc.stdout, missing_proc.stdout

# Verify STRATA_METAL_WHOLE_CHUNK in --serve mode (qwen35moe and looped inkling2 with STRATA_METAL_ICB=0)
for chunk in (1, 2):
    env = os.environ.copy()
    env.pop('STRATA_METAL_ICB', None)
    env['STRATA_METAL_WHOLE_CHUNK'] = str(chunk)
    proc = subprocess.run([exe, '--model', str(directory / 'tiny-qwen35moe.gguf'), '--serve', '--metal-memory', 'legacy',
                           '--max-context', '128', '--prompt-batch', '32', '--threads', '2', '--no-draft'],
                          input='GEN 4 1,2,3,4,5\nQUIT\n', capture_output=True, text=True, timeout=60, env=env)
    assert proc.returncode == 0, proc.stderr
    assert f'STRATA_METAL_WHOLE_CHUNK={chunk}' in proc.stderr, proc.stderr
    toks = [line.split()[1] for line in proc.stdout.splitlines() if line.startswith('T ')]
    assert ','.join(toks) == base_qwen.strip(), (chunk, toks, base_qwen)

ink_fp8_base = run('tiny-inkling2.gguf', '--metal-memory', 'legacy', '--kv', 'fp8',
                   expected='optimize=on memory=legacy kv=fp8')
env = os.environ.copy()
env['STRATA_METAL_WHOLE_CHUNK'] = '2'
env['STRATA_METAL_ICB'] = '0'
proc = subprocess.run([exe, '--model', str(directory / 'tiny-inkling2.gguf'), '--serve', '--metal-memory', 'legacy',
                       '--kv', 'fp8', '--window', '4', '--max-context', '128', '--prompt-batch', '32', '--threads', '2',
                       '--no-draft'],
                      input='GEN 4 1,2,3,4,5\nGEN 12 1,2,3,4,5\nQUIT\n', capture_output=True, text=True, timeout=60, env=env)
assert proc.returncode == 0, proc.stderr
assert 'Metal optimize=on memory=legacy kv=fp8' in proc.stderr, proc.stderr
assert 'STRATA_METAL_WHOLE_CHUNK=2' in proc.stderr, proc.stderr
done_turns = []
cur = []
for line in proc.stdout.splitlines():
    if line.startswith('T '):
        cur.append(line.split()[1])
    elif line.startswith('DONE '):
        done_turns.append(','.join(cur))
        cur = []
assert len(done_turns) == 2, done_turns
assert done_turns[0] == ink_fp8_base.strip(), ('inkling2 serve turn 1 chunk=2 icb=0', done_turns[0], ink_fp8_base)
ink_fp8_win12 = run('tiny-inkling2.gguf', '--metal-memory', 'legacy', '--kv', 'fp8', '--max-new', '12', '--window', '1')
assert done_turns[1] == ink_fp8_win12.strip(), ('inkling2 serve turn 2 window=4 chunk=2 icb=0', done_turns[1], ink_fp8_win12)

run('tiny-qwen35moe.gguf', '--no-metal-optimize', '--metal-memory', 'legacy', '--kv', 'fp16',
    expected='optimize=off memory=legacy kv=fp16')
run('tiny-qwen35moe.gguf', '--metal-optimize', '--no-metal-optimize', '--kv', 'fp16',
    expected='optimize=off memory=balanced kv=fp16')
run('tiny-qwen35moe.gguf', '--no-metal-optimize', '--metal-optimize',
    expected='optimize=on memory=balanced kv=q8_0')
run('tiny-gemma4.gguf', '--kv', 'q8_0', error="this is a 'gemma4' model")
run('tiny-qwen35moe-fp16.gguf', '--kv', 'q8_0', error='multiple of 32')
run('tiny-lfm.gguf', '--metal-memory', 'invalid', error='requires legacy or balanced')
print('Metal defaults: effective settings, explicit equivalence, STRATA_METAL_WHOLE_CHUNK, opt-outs and rejected unsupported formats')
