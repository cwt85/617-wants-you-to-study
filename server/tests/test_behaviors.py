"""用合成骨架測 B1~B6 各條規則。"""

from conftest import lying_pose, person, phone_pose, sleep_pose, upright

from vision import behaviors
from vision.behaviors import FeatureExtractor, b1_phone, b2_sleep, b3_lying, b4_gamepad, b5_idle_at_computer, b6_computer_game
from vision.behaviors.features import PersonFeatures, compute_static
from vision.types import Box


def test_upright_triggers_nothing(rules):
    f = compute_static(person(upright()), [], rules)
    result = behaviors.evaluate_all(f, rules)
    assert not any(active for active, _ in result.values())


def test_b1_phone_posture(rules):
    f = compute_static(person(phone_pose()), [], rules)
    assert f.hands_near_chest
    active, conf = b1_phone.evaluate(f, rules)
    assert active and conf == 0.6


def test_b1_phone_detected_raises_confidence(rules):
    phone = Box((90, 140, 110, 160), 0.8, "phone")
    f = compute_static(person(phone_pose()), [phone], rules)
    active, conf = b1_phone.evaluate(f, rules)
    assert active and conf == 0.9


def test_b1_phone_far_from_hands_is_ignored(rules):
    phone = Box((500, 500, 520, 520), 0.8, "phone")
    f = compute_static(person(upright()), [phone], rules)
    assert f.phone_near_hand == 0
    assert not b1_phone.evaluate(f, rules)[0]


def test_b2_sleep_requires_stillness(rules):
    fx = FeatureExtractor(rules)
    p = person(sleep_pose())
    # 觀察時間不夠 → motion 為 None → 不判定
    f = fx.compute(p, [], now=0.0)
    assert f.motion is None and not b2_sleep.evaluate(f, rules)[0]
    # 靜止 5 秒 → 成立
    for t in range(1, 6):
        f = fx.compute(person(sleep_pose()), [], now=float(t))
    assert f.motion is not None and f.motion < rules["still_motion_ratio"]
    assert b2_sleep.evaluate(f, rules)[0]


def test_b2_sleep_moving_is_not_sleep(rules):
    fx = FeatureExtractor(rules)
    for t in range(6):
        f = fx.compute(person(sleep_pose(dx=t * 15)), [], now=float(t))
    assert not b2_sleep.evaluate(f, rules)[0]


def test_b3_lying(rules):
    f = compute_static(person(lying_pose()), [], rules)
    assert f.torso_angle > 80
    active, conf = b3_lying.evaluate(f, rules)
    assert active and conf > 0.6
    # 躺著不動不應同時算成趴睡
    f.motion = 0.0
    assert not b2_sleep.evaluate(f, rules)[0]


def test_b4_gamepad_between_hands(rules):
    pad = Box((90, 140, 115, 160), 0.7, "gamepad")
    f = compute_static(person(phone_pose()), [pad], rules)
    assert b4_gamepad.evaluate(f, rules) == (True, 0.7)
    far = Box((400, 400, 420, 420), 0.7, "gamepad")
    f = compute_static(person(phone_pose()), [far], rules)
    assert not b4_gamepad.evaluate(f, rules)[0]


def test_b5_b6_from_vlm(rules):
    assert b5_idle_at_computer.evaluate(PersonFeatures(vlm_activity="idle_at_computer"), rules)[0]
    assert not b5_idle_at_computer.evaluate(PersonFeatures(vlm_activity="working"), rules)[0]
    assert b6_computer_game.evaluate(PersonFeatures(vlm_activity="computer_game"), rules)[0]
    assert not b6_computer_game.evaluate(PersonFeatures(), rules)[0]


def test_thresholds_from_config():
    th = behaviors.thresholds_from_config({"B1_phone": 10, "B2_sleep": None, "B5_idle_at_computer": 300})
    assert th == {"B1": 10.0, "B5": 300.0}
