import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import sklearn

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.preprocessing import StandardScaler #scale the data
from sklearn.metrics import root_mean_squared_error #evaluate the data


input = input("Pick a stock ticker to predict its price using LSTM model:")

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu") #use GPU is available
ticker = input #stock ticker symbol
df = yf.download(ticker, '2020-01-01')
df.Close.plot(figsize=(12,6))

#print(df)

scaler = StandardScaler()
df['Close'] = scaler.fit_transform(df[['Close']])
print(df.Close)

seq_length = 5 #last 5 days
data = []
for i in range(len(df) - seq_length):
    data.append(df.Close[i:i+seq_length]) #create sequences of 5 days and moves 1 to the right

data = np.array(data)

train_size = int(len(data) * 0.8) #80% for training, 20% for testing
X_train = torch.from_numpy(data[:train_size, :-1, :]).type(torch.Tensor).to(device) #inputs from day 0 to day 29
y_train = torch.from_numpy(data[:train_size, -1, :]).type(torch.Tensor).to(device)#targets are day 30
X_test = torch.from_numpy(data[train_size:, :-1, :]).type(torch.Tensor).to(device)# inputs from day 0 to day 29 other 20%
y_test = torch.from_numpy(data[train_size:, -1, :]).type(torch.Tensor).to(device) #targets are day 30 other 20%

class PredictionModel(nn.Module): #computer brain
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim): #initialize the model 
        super(PredictionModel, self).__init__() 
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True) #LSTM layer for patterns 
        self.fc = nn.Linear(hidden_dim, output_dim) #fully connected layer to output prediction

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=device) #initial hidden state
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=device) #initial cell state
 
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))
        out = self.fc(out[:, -1, :])
        return out

model = PredictionModel(input_dim=1, hidden_dim=32, num_layers=2, output_dim=1).to(device)
criterion = nn.MSELoss() #mean squared error loss punishes model for large errors
optimizer = optim.Adam(model.parameters(), lr=0.001) #Adam optimizer

num_epochs = 1000 #number of training iterations
for i in range(num_epochs):
    y_train_pred = model(X_train) #make predictions on training data

    loss = criterion(y_train_pred, y_train)

    if i % 25 == 0:
        print(i, loss.item())

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


model.eval()
y_test_pred = model(X_test)

y_train_pred = scaler.inverse_transform(y_train_pred.detach().cpu().numpy())
y_train = scaler.inverse_transform(y_train.detach().cpu().numpy())
y_test_pred = scaler.inverse_transform(y_test_pred.detach().cpu().numpy())
y_test = scaler.inverse_transform(y_test.detach().cpu().numpy())

train_rmse = root_mean_squared_error(y_train[:, 0], y_train_pred[:, 0])
test_rmse = root_mean_squared_error(y_test[:, 0], y_test_pred[:, 0])    

print(train_rmse)
print(test_rmse)

def add_features(df:pd.DataFrame)->pd.DataFrame:

    df = df.copy()

    df["ret"] = df["Close"].pct_change() # daily returns 
    df["log_ret"] = np.log(df["Close"]).diff() # log returns
    print("perctenage gain orloss", df)
    return df


fig = plt.figure(figsize=(12,10))

gs = fig.add_gridspec(4, 1)

ax1 = fig.add_subplot(gs[:3, 0])
ax1.plot(df.iloc[-len(y_test):].index, y_test, color='blue', label='Actual Price')
ax1.plot(df.iloc[-len(y_test):].index, y_test_pred, color='red', label='Predicted Price')
ax1.legend()
plt.title(f'{ticker} Price Prediction')
plt.xlabel('Date')
plt.ylabel('Price')

ax2 = fig.add_subplot(gs[3, 0])
ax2.axhline(test_rmse, color='green', linestyle='--', label='Test RMSE')
ax2.plot(df[-len(y_test):].index, abs(y_test - y_test_pred), color='orange', label='Prediction Error')
ax2.text(
    df[-len(y_test):].index[0],   # left side of plot
    test_rmse,                    # height = RMSE line
    f'RMSE = {test_rmse:.4f}',
    color='green',
    verticalalignment='bottom'
)

plt.title('Prediction Error')
plt.xlabel('Date')
plt.ylabel('Error')
plt.tight_layout()



print("Python OK")
print("Torch:", torch.__version__)
plt.show()
print 
