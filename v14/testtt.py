import numpy as np
import copy

a = np.array([[1, 2, 3], [4, 5, 6]])
# b = a.copy()
# b[0, 0] = 99
# print(a)
# print(b)


b = a.copy()
b[1, 1] = a[0, 0] + 1
b[0, 2] = 42
print(a)
print(b)

