import torch.nn as nn
import torch

class bookpricemodel(nn.Module):
    def __init__(self,input_size):
        super().__init__()
        self.layer1=nn.Linear(input_size,128)
        self.layer2=nn.Linear(128,64)
        self.output=nn.Linear(64,1)
    
    def forward(self,x):
        x=self.layer1(x)
        x=torch.relu(x)
        
        x=self.layer2(x)
        x=torch.relu(x)
        
        x=self.output(x)
        
        return x