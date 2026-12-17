import torch
import sklearn.model_selection
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

C = 5
max_epoch = 20

split = sklearn.model_selection.train_test_split

#check if the pytorch environment is valid
if torch.cuda.is_available():
    print("Load torch successfully")

class MyError(Exception):
    pass

def Cross_Entropy(p,remaining,Y):
    return (1 / p.shape[1]) * sum([-torch.log(p[Y[i + len(Y) - remaining],i]) for i in range(p.shape[1])])

def softmax(X,W):
    Y_pred = W.T @ X
    Y_pred = Y_pred - Y_pred.amax(dim=0,keepdim=True) # lift the precision

    Y_pred_exp = torch.exp(Y_pred)
    denom = Y_pred_exp.sum(dim=0)
    return Y_pred_exp / denom

#data processing
#1. read the .tsv documents via pd
#The default dir is proj1/
train = pd.read_csv('data/new_train.tsv', sep='\t',
                    header=None, names=['text', 'label'])

test = pd.read_csv('data/new_test.tsv', sep='\t',
                   header=None, names=['text', 'label'])

x_train = train['text'].tolist()
y_train = torch.tensor(train['label'].tolist(), dtype=torch.int16)

x_test = test['text'].tolist()
y_test = torch.tensor(test['label'].tolist(), dtype=torch.int16)

if len(x_train) == 8528 and len(y_train) == 8528 and len(x_test) == 3309 and len(y_test) == 3309:
    print("All files were successfully opened.")
else:
    raise MyError("Files failed to read")

#2. split the original data into training set, validation set and test set
x_train, x_val, y_train, y_val = split(
    x_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

#3. extract the feature of x and generate tensors from them, updating the parametres spontaneously
# use mini-batch to shrink the space occupation
#the n = 1 circumstance corresponds to the BoW feature extraction


def str_to_int(x,x_int,remaining,batch_size,n,word_bag):
    for i in range(batch_size):
        x_str = ['$',''] if n > 1 else ['']
        for char in x[i + len(x) - remaining]:
            if char != ' ':
                x_str[-1] += char
            else:
                x_str.append('')
        if n > 1 : x_str.append('#')
        for j in range(0,len(x_str) - n + 1):
            tup = tuple(x_str[j + k] for k in range(n))
            if tup in word_bag:
                 x_int[i][word_bag[tup]] += 1

def N_gram(x_train,x_val,n,loss,alpha):
    word_bag = {}
    remaining = len(x_train)
    remaining_val = len(x_val)
    batch_size = 64
    batch_size_val = 64
    patience = 3
    min_improve = 0.001
    counter = 0
    LOSS_val_best = torch.inf

    for comment in x_train:
        x_str = ['$',''] if n > 1 else ['']
        for char in comment:
            if char != ' ':
                x_str[-1] += char
            else:
                x_str.append('')
        if n > 1: x_str.append('#')
        for i in range(0,len(x_str) - n + 1):
            tup = tuple(x_str[i + k] for k in range(n))
            if tup not in word_bag.keys():
                word_bag[tup] = len(word_bag.keys())




    W = torch.zeros((len(word_bag.keys()) + 1,C),dtype=torch.float32)

    for i in range(max_epoch):

        #randomize the order of training data
        index = torch.randperm(len(x_train))
        x_train[:] = [x_train[i] for i in index.tolist()]
        y_train[:] = y_train[index]


        while remaining > 0 : 

            if remaining < batch_size:
                batch_size = remaining
            
            x_train_int = torch.zeros(
            (batch_size, len(word_bag)),
            dtype=torch.float32
            )
            
            str_to_int(x_train,x_train_int,remaining,batch_size,n,word_bag)
            X = x_train_int

            #start the learning process
            X = X.T
            ones = torch.ones((1, X.shape[1]))
            X = torch.cat((X, ones), dim=0)

            p = softmax(X,W) 
            LOSS = loss(p,remaining,y_train)

            start = len(y_train) - remaining
            y_batch = y_train[start:start + batch_size].long()
            Y = torch.zeros_like(p)
            Y[y_batch, torch.arange(batch_size)] = 1

            W += (alpha / batch_size) * (X @ (Y - p).T)
            remaining -= batch_size
            

        #check on the validation set
        LOSS_val = 0
        while remaining_val > 0 : 
                
            if remaining_val < batch_size_val:
                batch_size_val = remaining_val
                    
            x_val_int = torch.zeros(
            (batch_size_val, len(word_bag)),
            dtype=torch.float32
            )
                    
            str_to_int(x_val,x_val_int,remaining_val,batch_size_val,n,word_bag)
            X_val = x_val_int
            X_val = X_val.T
            ones_val = torch.ones((1, X_val.shape[1]))
            X_val = torch.cat((X_val, ones_val), dim=0)
            p_val = softmax(X_val,W)
            LOSS_val += loss(p_val,remaining_val,y_val) * batch_size_val

            remaining_val -= batch_size_val

        LOSS_val /= len(x_val) #get the average loss on the val set of this train batch
        if LOSS_val > LOSS_val_best - min_improve :
            counter += 1
        else:
            counter = 0
        if LOSS_val < LOSS_val_best : 
            LOSS_val_best = LOSS_val
            best_W = W.clone()

        if counter >= patience:
            return best_W,word_bag

        
        remaining_val = len(x_val)
        batch_size_val = 64

        remaining = len(x_train)
        batch_size = 64
    return best_W,word_bag
    
#start testing and visualization

alpha_set = {1,0.1,0.01,0.001,0.0001}


for alpha in alpha_set:
    W,word_bag = N_gram(x_train,x_val,3,Cross_Entropy,alpha)
    print("Training over for {0}".format(alpha))

    #process the X_test data and use argmax to derive Y_pred
    x_test_int = torch.zeros(
    (len(x_test), len(word_bag)),
    dtype=torch.float32
    )
            
    str_to_int(x_test,x_test_int,len(x_test),len(x_test),3,word_bag)
    X = x_test_int

    X = X.T
    ones = torch.ones((1, X.shape[1]))
    X = torch.cat((X, ones), dim=0)
    p = softmax(X,W) 
    Y_pred = p.argmax(dim=0)
    print(classification_report(y_test,Y_pred))
