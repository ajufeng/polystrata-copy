"""Hand-labeled cumulative ASR hypotheses, no audio. Each string replaces the last."""
from decision_cases_zh import TASKS

# (active action or None, cumulative partials, expected decisions per partial)
STREAMS = {
    "intent": [
        (None, "帮我|帮我打开|帮我打开微|帮我打开微信|帮我打开微信客户端",
         "ignore ignore ignore open_app open_app"),
        (None, "麻烦|麻烦切换到|麻烦切换到飞输|麻烦切换到飞书|麻烦切换到飞书吧",
         "ignore ignore ignore open_app open_app"),
        (None, "请|请按|请按回车|请按回车键|请按两下回车键",
         "ignore ignore press_key press_key press_key"),
        (None, "在光标处|在光标处输入|在光标处输入会议|在光标处输入会议取消|在光标处输入会议改期",
         "ignore ignore dictate dictate dictate"),
        (None, "嗯|嗯先等一下|嗯先等一下别点|嗯先等一下别点了|嗯先等一下别点确认",
         "ignore stop stop stop stop"),
        (None, "你看|你看看屏幕|你看看屏幕上|你看看屏幕上的报错|你看看屏幕上的报错是什么",
         "ignore look look look look"),
        (None, "他说|他说打开|他说打开浏览器|他说打开浏览器会|他说打开浏览器会很卡",
         "ignore ignore ignore ignore ignore"),
        (None, "帮我点|帮我点一下|帮我点一下右上角的|帮我点一下右上角的保存|帮我点一下左上角的保存",
         "ignore ignore ignore look look"),
    ],
    "cut": [
        (None, "请先|请先打开|请先打开日历|请先打开日历然后|请先打开日历然后看看今天的安排", "00111"),
        (None, "把这段|把这段文字|把这段文字翻译成|把这段文字翻译成英文|把这段文字翻译成英语", "00011"),
        (None, "给小|给小王|给小王发一句|给小王发一句马上到|给小王发一句马上到别着急", "00011"),
        (None, "先|先截个图|先截个图再|先截个图再发给|先截个图再发给组长", "01111"),
        (None, "我想把|我想把字号|我想把字号调到|我想把字号调到十四|我想把字号调到十六号", "00011"),
        (None, "打开|打开飞书|打开|打开微信|打开微信然后查一下", "01011"),
        (None, "如果|如果弹出|如果弹出确认框|如果弹出确认框就点|如果弹出确认框就点取消", "00001"),
        (None, "嗯先|嗯先按一下|嗯先按一下空格|嗯先按一下空格然后|嗯先按一下空格然后再按回车", "00111"),
    ],
    "revise": [
        ("把会议定在周二", "呃|呃不对|呃不对改到|呃不对改到周思|呃不对改到周四", "01111"),
        ("把邮件发给小李", "等|等一下别发|等一下别发给他|等一下别发给他发给|等一下别发给他发给小王", "01111"),
        ("打开微信", "然后|然后不对|然后不对应该是|然后不对应该是飞书|然后不对应该是飞书才对", "01111"),
        ("把字号调成十四号", "嗯|嗯就这样|嗯就这样啊不对|嗯就这样啊不对换成|嗯就这样啊不对换成十六号", "00111"),
        ("搜索明天的机票", "再|再帮我|再帮我只看|再帮我只看直飞|再帮我只看直飞的航班", "00000"),
        ("在搜索框里输入", "停|停止|停止自动|停止自动更心|停止自动更新", "00000"),
        ("给小王写一段话", "内容|内容是|内容是不要|内容是不要发|内容是不要发给别人", "00000"),
        ("把文档保存到桌面", "对|对就|对就是桌面|对就是桌面上|对就是桌面上新建的文件夹", "00000"),
    ],
}

# Milliseconds relative to the arrival of the first ASR update.
OFFSETS = [(0, 220, 440, 730, 1040), (0, 190, 480, 685, 1100),
           (0, 310, 510, 810, 1040), (0, 250, 530, 710, 990)]


def streams():
    for task, examples in STREAMS.items():
        for i, (prior, partials, labels) in enumerate(examples):
            if task == "intent":
                gold = labels.split()
            else:
                binary = ("wait", "ready") if task == "cut" else ("keep", "revise")
                gold = [binary[int(x)] for x in labels]
            texts = partials.split("|")
            assert len(texts) == len(gold) == 5
            assert all(x in TASKS[task][1] for x in gold)
            updates = []
            for j, text in enumerate(texts):
                kind = "first" if j == 0 else "append" if text.startswith(texts[j-1]) else "rewrite"
                assert j == 0 or text != texts[j-1]
                updates.append(dict(seq=j, at_ms=OFFSETS[i % 4][j], text=text, gold=gold[j], kind=kind))
            yield dict(id=f"{task}-{i+1:02d}", task=task, prior=prior, updates=updates)
