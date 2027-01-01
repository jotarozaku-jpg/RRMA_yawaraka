import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from yawaraka import wp
wp.init()
@wp.kernel
def probe(a: wp.array(dtype=float)):
    a[0] = 42.0

a = wp.zeros(1, device="cuda:0")
wp.launch(probe, 1, [a], device="cuda:0")
assert a.numpy()[0] == 42
print("cuda:0 OK")

