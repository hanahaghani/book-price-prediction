#libraries
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from sklearn.model_selection import train_test_split 
from torch.utils.data import TensorDataset,DataLoader
from utils.models import bookpricemodel
from matplotlib.patches import FancyBboxPatch

#import data
data=pd.read_csv('book_scrapy/books.csv')
data=data.drop(columns='url')
data.info()
print(data.describe())
x=data.drop(columns='price')
y=data['price']

#data one hot encoder & tf_idf

category=x[['category']]
encoder=OneHotEncoder(sparse_output=False,drop='first')
category_encoded=encoder.fit_transform(category)

title=x['title']
vectorised=TfidfVectorizer()
title_vectorised=vectorised.fit_transform(title)

#combine tf_idf & one hot encoder to create the final x

x=hstack([title_vectorised,category_encoded])
print(x.shape)

#make pd dataframe

x_df=pd.DataFrame(x.toarray())
print(x_df.head())

# split the data

x_train_full,x_test,y_train_full,y_test=train_test_split(x_df,y,test_size=0.2,random_state=42)
x_train,x_valid,y_train,y_valid=train_test_split(x_train_full,y_train_full,test_size=0.2,random_state=42)

#converd pd to numpy after to torch
datasets=[
    x_test,x_train,x_valid,
    y_test,y_train,y_valid
]

datasets=[data.to_numpy() for data in datasets]

datasets=[torch.tensor(data,dtype=torch.float32) for data in datasets]

x_test,x_train,x_valid,y_test,y_train,y_valid= datasets

y_train=y_train.unsqueeze(1)
y_test=y_test.unsqueeze(1)
y_valid=y_valid.unsqueeze(1)

print(y_train.shape)

#tensor dataset

train_dataset=TensorDataset(x_train,y_train)
test_dataset=TensorDataset(x_test,y_test)
valid_dataset=TensorDataset(x_valid,y_valid)

#dataloader

train_dataloader=DataLoader(
    train_dataset,batch_size=32,shuffle=True
)
test_dataloader=DataLoader(
    test_dataset,batch_size=32
)
valid_dataloader=DataLoader(
    valid_dataset,batch_size=32
)

# build model
torch.manual_seed(42)

model=bookpricemodel(x_train.shape[1])
criteion=nn.MSELoss()
optimizer=torch.optim.Adam(
    model.parameters(),lr=0.001,weight_decay=0.00001
)
epochs=20

#training loop

train_losses=[]
valid_losses=[]

for epoch in range(epochs):
    # -------- Training --------
    model.train()

    total_train_loss = 0

    for X_batch, y_batch in train_dataloader:

        optimizer.zero_grad()

        prediction = model(X_batch)

        loss = criteion(prediction, y_batch)

        loss.backward()

        optimizer.step()

        total_train_loss += loss.item()

    train_loss = total_train_loss / len(train_dataloader)


    # -------- Validation --------
    model.eval()

    total_valid_loss = 0

    with torch.no_grad():

        for X_batch, y_batch in valid_dataloader:

            prediction = model(X_batch)

            loss = criteion(prediction, y_batch)

            total_valid_loss += loss.item()

    valid_loss = total_valid_loss / len(valid_dataloader)


    # -------- Save Losses --------
    train_losses.append(train_loss)
    valid_losses.append(valid_loss)


    print(
        f"Epoch {epoch + 1}: "
        f"Train Loss = {train_loss:.4f}, "
        f"Validation Loss = {valid_loss:.4f}"
    )
    
#testing the model

model.eval()
total_test_loss=0

with torch.no_grad():
    for x_batch,y_batch in test_dataloader:
        prediction=model(x_batch)
        loss=criteion(prediction,y_batch)
        total_test_loss +=loss.item()
    
    avg_test_loss=total_test_loss/len(test_dataloader)
    print(f'test loss:{avg_test_loss:.4f}')

  
  
#visualize the neural network layer

#in line
fig, ax = plt.subplots(figsize=(10, 4))

layers = [
    ("Input", "2461 features"),
    ("Hidden Layer 1", "128 neurons"),
    ("ReLU", ""),
    ("Hidden Layer 2", "64 neurons"),
    ("ReLU", ""),
    ("Output", "1 neuron")
]

x_positions = range(len(layers))

for i, (title, subtitle) in enumerate(layers):

    box = FancyBboxPatch(
        (i, 0),
        1.4,
        1.2,
        boxstyle="round,pad=0.05"
    )

    ax.add_patch(box)

    ax.text(
        i + 0.7,
        0.75,
        title,
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold"
    )

    ax.text(
        i + 0.7,
        0.4,
        subtitle,
        ha="center",
        va="center",
        fontsize=8
    )

    if i < len(layers) - 1:
        ax.annotate(
            "",
            xy=(i + 1, 0.6),
            xytext=(i + 1.4, 0.6),
            arrowprops=dict(arrowstyle="->")
        )

ax.set_xlim(-0.3, len(layers))
ax.set_ylim(-0.2, 1.5)
ax.axis("off")

plt.tight_layout()
plt.savefig('img/hiddenlayer.png')
plt.show()


#nural network hiden layer
def draw_layer(ax, x, n_neurons, label):
    y = np.linspace(-1, 1, n_neurons)

    ax.scatter(
        np.full(n_neurons, x),
        y,
        s=500,
        zorder=2
    )

    ax.text(
        x,
        1.25,
        label,
        ha="center",
        fontsize=11
    )

    return y


def connect_layers(ax, x1, y1, x2, y2):

    for start in y1:
        for end in y2:
            ax.plot(
                [x1, x2],
                [start, end],
                linewidth=0.5,
                alpha=0.4,
                zorder=1
            )


fig, ax = plt.subplots(figsize=(12, 6))

# تعداد نورون‌هایی که فقط برای نمایش می‌کشیم
input_y = draw_layer(ax, 0, 8, "Input\n2461 features")
hidden1_y = draw_layer(ax, 2, 7, "Hidden Layer 1\n128")
hidden2_y = draw_layer(ax, 4, 5, "Hidden Layer 2\n64")
output_y = draw_layer(ax, 6, 1, "Output\n1")

# اتصال‌ها
connect_layers(ax, 0, input_y, 2, hidden1_y)
connect_layers(ax, 2, hidden1_y, 4, hidden2_y)
connect_layers(ax, 4, hidden2_y, 6, output_y)

ax.set_xlim(-1, 7)
ax.set_ylim(-1.5, 1.6)
ax.axis("off")

plt.tight_layout()
plt.savefig('img/nural-layer.png')
plt.show()

#training loss vs validation loss

plt.figure(figsize=(8, 5))

plt.plot(train_losses, label="Training Loss")
plt.plot(valid_losses, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('img/train-valid-loss.png')
plt.show()

#saveing the model

os.makedirs("model", exist_ok=True)  # the directory is not part of the repo
torch.save(model.state_dict(),"model/book-price-model.pth")
