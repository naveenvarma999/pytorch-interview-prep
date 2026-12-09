import torch
a = torch.tensor(5)  # scaler
b = torch.tensor([1,2,3]) # 1D vector
c = torch.tensor([[1,2,3],[4,5,6]]) #2D matrix

print(a.shape, b.shape, c.shape)

print(c.shape)
print(c.dtype)
print(c.device)
print(c.size)


# Check yourself in code
# python
print(torch.tensor([[1.5, 2.0]]).shape)          # torch.Size([1, 2])
print(torch.tensor([[[1, 2], [3, 4]]]).shape)    # torch.Size([1, 2, 2])


# 
torch.tensor([1,2])
torch.zeros(2,3)


# 1. Create a 1-D tensor from the Python list [1, 2, 3, 4, 5].
#    Print it and its .shape
d = torch.tensor([1, 2, 3, 4, 5])
print(d)
print(d.shape)

# 2. Create a 3x4 tensor of zeros, and a 3x4 tensor of ones.
#    Print both.
e = torch.zeros(3,4)
f = torch.ones(3,4)
print(e)
print(f)


# 3. Create a tensor with values 0, 1, 2, ..., 9 using torch.arange.
torch.arange(10)   # 0,1,2,3,4,5,6,7,8,9



# 4. Create a 2x3 tensor of random numbers between 0 and 1 (torch.rand).
#    Set torch.manual_seed(42) first so you get the same numbers every run.
#    Run the file twice with the seed, then twice without it. Compare.
g = torch.rand(2,3)
print(g)

i = torch.manual_seed(42)
j = torch.rand(2,3)
print(j)


# 5. Create a 3x3 identity matrix (torch.eye).

k = torch.eye(3,3)
print(k)




# ---------- Part B: Inspecting tensors ----------
x = torch.tensor([[1, 2, 3], [4, 5, 6]])

# 6. Print x.shape, x.ndim (number of dimensions) and x.numel() (total number of elements).
#    predict first!
print(x.shape) # 2,3
print(x.ndim) # 2
print(x.numel()) # 6


# 7. Print x.dtype. Why is it int64 and not float32?
print(x.dtype) # int64
#  Why is it int64 and not float32?
# Because the tensor was created with integer values, and 
# PyTorch defaults to int64 for integer tensors.

# 8. Print x.device. Where does a tensor live by default?
print(x.device) # cpu




# ---------- Part D: Indexing and slicing ----------
m = torch.arange(1, 13).reshape(3, 4)
print(m)
# [[ 1,  2,  3,  4],
#  [ 5,  6,  7,  8],
#  [ 9, 10, 11, 12]]

# 12. Get the first row of m.
print(m[0, :])

# 13. Get the last column of m.
print(m[:, -1])

# 14. Get the single value 7.
print(m[1, 2])

# 15. Get the 2x2 block in the top-right corner: [[3, 4], [7, 8]]
print(m[0:2, 2:4])

# 16. Get all values greater than 6.
print(m[m > 6])



# ---------- Part E: Device and simple maths ----------

# 17. Pick "cuda" if a GPU is available, else "cpu". Move m to that device.
device = "cuda" if torch.cuda.is_available() else "cpu"
m = m.to(device)

# 18. Add 10 to every element of m. Multiply every element by 2.
m = m + 10
m = m * 2


# 19. Compute the sum, mean and max of m.
print(m.sum())
print(m.mean())
print(m.max())


# 20. Compute the sum of each COLUMN (shape [4]) and each ROW (shape [3]).
print(m.sum(dim=0))  # Sum of each column   
print(m.sum(dim=1))  # Sum of each row