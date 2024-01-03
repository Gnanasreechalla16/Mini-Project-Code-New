import numpy as np
import matplotlib.pyplot as plt 
from tkinter.filedialog import askopenfilename
from tensorflow.keras.models import Sequential
import cv2

import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Conv2D,MaxPooling2D,Flatten,Dense, Dropout

# === GETTING INPUT SIGNAL

filename = askopenfilename()
import matplotlib.image as mpimg
img = mpimg.imread(filename)

plt.imshow(img)
plt.title('ORIGINAL IMAGE')
plt.show()


# PRE-PROCESSING

h1=224
w1=224

dimension = (w1, h1) 
resized_image = cv2.resize(img,(h1,w1))

fig = plt.figure()
plt.title('RESIZED IMAGE')
plt.imshow(resized_image)
plt.show()
SP = np.shape(resized_image)
GRAY = resized_image[:,:,0] 

from skimage.feature import local_binary_pattern
from skimage.color import label2rgb

#feature extraction
# settings for LBP
radius = 3
n_points = 8 * radius

image = GRAY

def overlay_labels(image, lbp, labels):
    mask = np.logical_or.reduce([lbp == each for each in labels])
    return label2rgb(mask, image=image, bg_label=0, alpha=0.5)


def highlight_bars(bars, indexes):
    for i in indexes:
        bars[i].set_facecolor('r')

METHOD = 'uniform' #usully default, but this is more robust and can remove noise
image = GRAY

lbp = local_binary_pattern(image, n_points, radius, METHOD)
 #lbp - compares neighboring pixels to central pixel


def hist(ax, lbp):
    n_bins = int(lbp.max() + 1)
    return ax.hist(lbp.ravel(), density=True, bins=n_bins, range=(0, n_bins),
                   facecolor='0.5')


# plot histograms of LBP of textures
#display_image display histogram
fig, (ax_img, ax_hist) = plt.subplots(nrows=2, ncols=3, figsize=(9, 6)) #9" wide, 6" tall
plt.gray()
titles = ('edge', 'flat', 'corner')



w = width = radius - 1
edge_labels = range(n_points // 2 - w, n_points // 2 + w + 1)
flat_labels = list(range(0, w + 1)) + list(range(n_points - w, n_points + 2))
i_14 = n_points // 4            # 1/4th of the histogram
i_34 = 3 * (n_points // 4)      # 3/4th of the histogram
corner_labels = (list(range(i_14 - w, i_14 + w + 1)) +
                 list(range(i_34 - w, i_34 + w + 1)))

label_sets = (edge_labels, flat_labels, corner_labels)

#image
for ax, labels in zip(ax_img, label_sets):
    ax.imshow(overlay_labels(image, lbp, labels))

#histogram
for ax, labels, name in zip(ax_hist, label_sets, titles):
    counts, _, bars = hist(ax, lbp)
    #hist returns the count for each unique value in LBP image
    highlight_bars(bars, labels)
    ax.set_ylim(top=np.max(counts[:-1]))
    ax.set_xlim(right=n_points + 2)
    ax.set_title(name)
    

ax_hist[0].set_ylabel('Percentage-Distance')

for ax in ax_img:
   ax.axis('off')#sets x and y labels off 
    
plt.show()

LBP_fea = counts

Testfea = LBP_fea
    
import numpy as np
import cv2
from matplotlib import pyplot as plt

#working with dataset
test_data1 = os.listdir('Dataset/benign/')
test_data2 = os.listdir('Dataset/malignant/')
test_data3 = os.listdir('Dataset/normal/')

dot= [] #appending resized gray images to dot
labels_target = [] #for each image, assign 0,1,2 for respective type

for img in test_data1:
    
    try:
        img_1 = plt.imread('Dataset/benign' + "/" + img)
        img_resize1 = cv2.resize(img_1,((224, 224)))
        try:
            GRAY = img_resize1[:,:,0]
        except:
            GRAY = img_resize1        
        
        dot.append(np.array(GRAY))
        labels_target.append(0)
        
    except:
        None
        
for img in test_data2:
    
    try:
        img_2 = plt.imread('Dataset/malignant/'+ "/" + img)
        img_resize2 = cv2.resize(img_2,(224, 224))
        try:
            GRAY = img_resize2[:,:,0]
        except:
            GRAY = img_resize2            
        dot.append(np.array(GRAY))
        labels_target.append(1)
        
    except:
        None

for img in test_data3:
    
    try:
        img_3 = plt.imread('Dataset/normal/'+ "/" + img)
        img_resize3 = cv2.resize(img_3,(224, 224))
        try:
            GRAY = img_resize3[:,:,0]
        except:
            GRAY = img_resize3        
        dot.append(np.array(GRAY))
        labels_target.append(2)
        
    except:
        None

#training and testing - dot : input data, labels_target : labels for images, test_size : proportion of data to be used as testing, random_state : sets seed(reproducibility)
x_train, x_test, y_train, y_test = train_test_split(dot,labels_target,test_size = 0.2, random_state = 101)

x_train1=np.zeros((len(x_train),224,224)) #new array initialised to zero
#holds trained data after reshaping
try:
    
    for i in range(0,len(x_train)):
            x_train1[i,:,:,:]=x_train[i] #copying pixel values into corres row
except:
        
            x_train1[i,:,:]=x_train[i] #has a diff shape, but is still copied

x_test1=np.zeros((len(x_test),224,224))

try:
        
    for i in range(0,len(x_test)):
            x_test1[i,:,:,:]=x_test[i]     
except:

            x_test1[i,:,:]=x_test[i]



Trainfea = [] #list of all the histograms(extracted features) for each img in dataset
for ijk in range(0,len(labels_target)):
    
    
    image = dot[ijk]
    
    lbp = local_binary_pattern(image, n_points, radius, METHOD)
    w = width = radius - 1
    edge_labels = range(n_points // 2 - w, n_points // 2 + w + 1)
    flat_labels = list(range(0, w + 1)) + list(range(n_points - w, n_points + 2))
    i_14 = n_points // 4            # 1/4th of the histogram
    i_34 = 3 * (n_points // 4)      # 3/4th of the histogram
    corner_labels = (list(range(i_14 - w, i_14 + w + 1)) +
                     list(range(i_34 - w, i_34 + w + 1)))
    
    label_sets = (edge_labels, flat_labels, corner_labels)

    for ax, labels, name in zip(ax_hist, label_sets, titles):
        counts, _, bars = hist(ax, lbp)
    Trainfea.append(counts)


from keras.utils import to_categorical


y_train1=np.array(y_train)
y_test1=np.array(y_test)

#one hot encode : transforms each catgorical value to binary vectore repr, each elmt corres unique category
train_Y_one_hot = to_categorical(y_train1)
test_Y_one_hot = to_categorical(y_test)


x_train2=np.zeros((len(x_train),50,50,3))
for i in range(0,len(x_train)):
        x_train2[i,:,:]=x_train2[i]

x_test2=np.zeros((len(x_test),50,50,3))
for i in range(0,len(x_test)):
        x_test2[i,:,:]=x_test2[i]

print("-----------------------------------------------")
print("------> Convolutional Neural Network  ")
print("------------------------------------------------")
print()

# initialize the model
model=Sequential()


#CNN layes 
model.add(Conv2D(filters=16,kernel_size=2,padding="same",activation="relu",input_shape=(50,50,3)))
model.add(MaxPooling2D(pool_size=2))

model.add(Conv2D(filters=32,kernel_size=2,padding="same",activation="relu"))
model.add(MaxPooling2D(pool_size=2))

model.add(Conv2D(filters=64,kernel_size=2,padding="same",activation="relu"))
model.add(MaxPooling2D(pool_size=2))

model.add(Dropout(0.2))
model.add(Flatten())

model.add(Dense(500,activation="relu"))

model.add(Dropout(0.2))

model.add(Dense(3,activation="softmax"))

#summary the model 
model.summary()

#compile the model 
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
y_train1=np.array(y_train)

train_Y_one_hot = to_categorical(y_train1)
test_Y_one_hot = to_categorical(y_test)

#fit the model 
history=model.fit(x_train2,train_Y_one_hot,batch_size=2,epochs=2,verbose=1)
accuracy = model.evaluate(x_test2, test_Y_one_hot, verbose=1)


# Random Forest 

from sklearn.ensemble import RandomForestClassifier
clf = RandomForestClassifier(max_depth=2, random_state=0)
clf.fit(Trainfea, labels_target)
print(clf.predict([Testfea]))
Class = clf.predict([Testfea])


# Hybrid

# create the sub-models
estimators = []
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier

model11 = KNeighborsClassifier(n_neighbors=3)
estimators.append(('KNN', model11))

model12 = RandomForestClassifier(max_depth=2, random_state=0)
estimators.append(('randomforest', model12))


from sklearn import svm
model13 = svm.SVC(kernel='linear')
estimators.append(('svm',model13))

ensemble = VotingClassifier(estimators)
ensemble.fit(Trainfea, labels_target)
y_pred = ensemble.predict([Testfea])   

Class = y_pred
print('----------- Classification Result --------------')  
print('Class Value =',str(int(Class)))
 
print('----------- Hybrid (Random Forest - KNN - SVM )Algorithm Class --------------')  
print('Class =',y_pred)

from sklearn import tree
clf1 = tree.DecisionTreeClassifier()
clf1 = clf1.fit(Trainfea, labels_target)
Class1 = clf1.predict([Testfea])   

if int(Class1) == 0:
    print('-------------------')
    print('Identified ---')
    print('Benign')
    print('-------------------')
    
elif int(Class1) == 1:
    print('-------------------')    
    print('Identified ---')    
    print('Malignant')
    print('-------------------')
    
elif int(Class1) == 2:
    print('-------------------')    
    print('Identified ---')    
    print('Normal')
    print('-------------------')
    
y_pred = ensemble.predict(Trainfea)   
Class = clf.predict(Trainfea)

from sklearn.metrics import accuracy_score

Accuracy_Hybrid = 100 - accuracy_score(labels_target,y_pred)

print("Performance Analysis")
print()
error = accuracy[0]
acc_cnn=100-error
print("1. CNN Accuracy =",acc_cnn,'%')
print()
error=100-acc_cnn
print("2. CNN Error Rate =",error)
print()

print('3. Accuracy of Hybrid Algorithm = ',Accuracy_Hybrid,' %')
print()
print('4. Error Rate of Hybrid Algorithm = ',100-Accuracy_Hybrid,' %')
print()

