#importing necessary libraries
import os
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from PIL import Image
import numpy as np
import cv2
import imutils
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from tkinter import filedialog
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
    
#binary features indicating the presence or absence of a particular category.
encoder = OneHotEncoder()
encoder.fit([[0], [1]])

data = []
paths = []
result = []

for r, d, f in os.walk(r'augmented-images/yes'):
    for file in f:
        if '.jpg' in file:
            paths.append(os.path.join(r, file))
    
for path in paths:
    img = Image.open(path)
    img = img.resize((224,224))
    img = np.array(img)
    if(img.shape == (224,224,3)):
        data.append(np.array(img))
        result.append(encoder.transform([[0]]).toarray()) #this means that image contains a positive result
# This cell updates result list for images with tumor

#similarly for negative result
from PIL import Image
paths = []
for r, d, f in os.walk(r"augmented-images/no"):
    for file in f:
        if '.jpg' in file:
            paths.append(os.path.join(r, file))

for path in paths:
    img = Image.open(path)
    img = img.resize((224,224))
    img = np.array(img)
    if(img.shape == (224,224,3)):
        data.append(np.array(img))
        result.append(encoder.transform([[1]]).toarray())

data = np.array(data)    
result = np.array(result)
result = result.reshape(2064,2) #array is reshaped to have 2064 rows and 2 columns, 2064 - dataset images, 2 - binary vector

x_train,x_test,y_train,y_test = train_test_split(data, result, test_size=0.2, shuffle=True, random_state=0)
    
#cnn
    
model = Sequential() #creates new sequential model

model.add(Conv2D(32, kernel_size=(2, 2), input_shape=(224, 224, 3), padding = 'Same'))  #32 filters, padding set to 0 => outputs have same dimensions as input
model.add(Conv2D(32, kernel_size=(2, 2),  activation ='relu', padding = 'Same'))#relu =  Rectified Linear Unit 

    
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))
    
model.add(Conv2D(64, kernel_size = (2,2), activation ='relu', padding = 'Same'))
model.add(Conv2D(64, kernel_size = (2,2), activation ='relu', padding = 'Same'))
    
model.add(BatchNormalization()) #to improve the performance of neural networks.
model.add(MaxPooling2D(pool_size=(2,2), strides=(2,2))) # to downsample the feature maps.
model.add(Dropout(0.25)) # to prevent overfitting in neural networks.

model.add(Flatten()) #converts 2D to 1D feature vector
    
model.add(Dense(512, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(2, activation='softmax'))
#Softmax assigns probabilities to each class label,
# representing the model's predicted probability distribution over the classes

model.compile(loss = "categorical_crossentropy", optimizer='Adamax', metrics=['accuracy'])
print(model.summary())
history = model.fit(x_train, y_train, epochs = 3, batch_size = 50, verbose = 1,validation_data = (x_test, y_test)) #training data
cnn=model.evaluate(x_test,y_test,verbose=1)[1]*100 #evaluates performance of trained model
print('CNN accuracy is:',cnn,'%')
    
model.save('brain_tumor.h5')
    
from keras.models import load_model
model = load_model('brain_tumor.h5')
    
def names(number):
    if number==0:
        return ' a Tumor'
    else:
        return 'not a tumor'
    
from matplotlib.pyplot import imshow
from tkinter import filedialog
import PIL

#preprocessing
img =  filedialog.askopenfilename()
s = img
image_dir="augmented-images/"
head_tail = os.path.split(img)
fileNo=head_tail[1].split('.')
        #load the image
img = cv2.imread(head_tail[0]+'/'+fileNo[0]+'.jpg')
        #convert to gray scale
gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        #apply thresholding to create a binary image
ret, thresh = cv2.threshold(gray,150,255,cv2.THRESH_OTSU)
ret, markers = cv2.connectedComponents(thresh)  #ret = number of components, marker = labeled array with unique integer label
    
   #Get the area taken by each component. Ignore label 0 since this is the background. (Computes area of each connected component).
marker_area = [np.sum(markers==m) for m in range(np.max(markers)) if m!=0] 
    #Get label of largest component by area
largest_component = np.argmax(marker_area)+1 #Add 1 since we dropped zero above                        
    #Get pixels which correspond to the brain. Creates binary mask that has value 1 for pixels that belong to largest connected component
brain_mask = markers==largest_component
    
brain_out = img.copy()
    #In a copy of the original image, clear those pixels that don't correspond to the brain. (Lie outside the largest component).
brain_out[brain_mask==False] = (0,0,0)#skull removal

gray = cv2.cvtColor(brain_out, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (5, 5), 0) #5,5 is the kernel size and 0 is the standard deviation.

#applies thresholding to blurred grayscale image using threshold value 150.
#pixels with intensities greater than threshold are set to 255(white)
thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)[1]
cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) #only outermost contours are to be detected
cnts = imutils.grab_contours(cnts)#extracts contour
c = max(cnts, key=cv2.contourArea)

# extreme points.. argmin,argmax - find coordinates of left,right,top and bottom points of contour
extLeft = tuple(c[c[:, :, 0].argmin()][0])
extRight = tuple(c[c[:, :, 0].argmax()][0])
extTop = tuple(c[c[:, :, 1].argmin()][0])
extBot = tuple(c[c[:, :, 1].argmax()][0])

# crop new image out of the original image using the four extreme points (left, right, top, bottom)
new_image = thresh[extTop[1]:extBot[1], extLeft[0]:extRight[0]]
plt.imshow(img)
plt.title('Original Image')
plt.show()
print(img.shape)
plt.imshow(brain_out)
plt.title('Skull Removal')
plt.show()
plt.imshow(thresh, cmap='gray')
plt.title('Segmented Image')
plt.show()
plt.imshow(new_image, cmap='gray')
plt.title('Cropped Image')
plt.show()


#Image = filedialog.askopenfilename()
imgs = PIL.Image.open(s)
x = np.array(imgs.resize((224,224)))
x = x.reshape(1,224,224,3)
res = model.predict_on_batch(x)
classification = np.where(res == np.amax(res))[1][0]  #to determine predicted class label
print('This Is ' + names(classification))
   # return classification