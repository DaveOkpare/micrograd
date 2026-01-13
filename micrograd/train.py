from nn import MLP

xs = [
  [2.0, 3.0, -1.0, 1.0],
  [3.0, -1.0, 0.5, -1.0],
  [0.5, 1.0, 1.0, 0.5],
  [1.0, 1.0, -1.0, -0.5],
]
ys = [1.0, -1.0, -1.0, 1.0]

model = MLP(4, [4, 4, 1])

for k in range(100):
    y_pred = [model(x) for x in xs]
    loss = sum((yout - y)**2 for y, yout in zip(ys, y_pred))

    for p in model.params():
        p.grad = 0.0
    loss.backward()
    for p in model.params():
        p.data -= 0.01 * p.grad
    print(f"step {k}: loss = {loss.data}")
    print(f"y_pred = {y_pred}", "\n")
