from src.replay_buffer import ReplayBuffer

def test_push_and_sample():
    buffer = ReplayBuffer(5)
    for i in range(3):
        buffer.push([i], i % 2, float(i), [i + 1], False)
    assert len(buffer) == 3
    batch = buffer.sample(2)
    assert len(batch) == 2

def test_capacity_limit():
    buffer = ReplayBuffer(2)
    for i in range(3):
        buffer.push([i], 0, 1.0, [i + 1], False)
    assert len(buffer) == 2
