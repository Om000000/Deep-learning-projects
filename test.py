import torch
import torch.nn as nn

#model creation
torch.manual_seed(0)
model=nn.Linear(1,1)

#dataset
x=torch.tensor([[1.0],[2.0],[3.0]])
y=torch.tensor([[2.0],[4.0],[6.0]])

#training of model
optimizer=torch.optim.SGD(model.parameters(),lr=0.01)
loss_fn=nn.MSELoss()


#model learning
for i in range(3000):
  pred=model(x)
  loss=loss_fn(pred,y)
  optimizer.zero_grad()
  loss.backward()
  optimizer.step()


#output/display
print(model(torch.tensor([[5.0]])).item())
print("GPU RENDER ",torch.cuda.is_available())
print(model.weight.data,model.bias.data)