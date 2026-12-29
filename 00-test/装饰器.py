import time
from functools import wraps

def timer(func):
    def wrapper(*args, **kwargs):
        t0 = time.time()
        res = func(*args, **kwargs)
        print(f"{func.__name__} 耗时: {time.time() - t0:.2f}s")
        return res
    return wrapper

@timer
def slow_add(a, b):
    time.sleep(0.5)
    return a + b

print(slow_add(2, 3))
# 输出:
# slow_add 耗时: 0.50s
# 5