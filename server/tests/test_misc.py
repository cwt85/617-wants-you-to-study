"""MJPEG 切割、多模態回覆解析、警報文字、設定合併。"""

from vision.alerts import behavior_message
from vision.sources.mjpeg import extract_jpegs
from vision.vlm import parse_response

from config import deep_merge


def test_extract_jpegs_across_chunks():
    jpg1 = b"\xff\xd8AAAA\xff\xd9"
    jpg2 = b"\xff\xd8BBBB\xff\xd9"
    stream = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg1 + b"\r\n--frame\r\n\r\n" + jpg2
    buf = bytearray()
    found = []
    for i in range(0, len(stream), 7):  # 故意切成很小的片段
        buf.extend(stream[i : i + 7])
        found += extract_jpegs(buf)
    assert found == [jpg1, jpg2]


def test_parse_vlm_response():
    text = '```json\n{"#3": {"activity": "phone", "detail": "靠在椅背上用手機看影片"}, "#5": {"activity": "dance"}}\n```'
    assert parse_response(text) == {3: ("phone", "靠在椅背上用手機看影片"), 5: ("other", "")}
    assert parse_response("模型掛了") == {}


def test_behavior_message():
    assert behavior_message("#3", "滑手機", "滑手機。", 185) == "劉怡欣叫#3不要再滑手機 已3分鐘"
    assert behavior_message("小明", "摸魚", "正在躺著，。", 12) == "劉怡欣叫小明不要再躺著 已12秒"
    assert behavior_message("#1", "摸魚", "戴著帽子坐在椅子上面向桌子但沒有明顯操作電腦或讀書的動作。", 61) == "劉怡欣叫#1不要再摸魚 已1分鐘"
    assert behavior_message("#1", "趴睡", None, 61) == "劉怡欣叫#1不要再趴睡 已1分鐘"


def test_deep_merge():
    base = {"a": {"x": 1, "y": 2}, "b": [1]}
    assert deep_merge(base, {"a": {"y": 3}, "b": [2]}) == {"a": {"x": 1, "y": 3}, "b": [2]}
    assert base["a"]["y"] == 2  # 不改動原本的 dict
