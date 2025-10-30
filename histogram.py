
import cv2
import numpy as np
import matplotlib.pyplot as plt


img = cv2.imread("lena.jpg", 0)
plt.imshow(img, cmap='gray')
plt.title("original image")
plt.axis("off")
plt.show()

L=256
plt.hist(img.ravel(),256,[0,256])
plt.show()

equalized_img=np.zeros_like(img)
img_h,img_w=img.shape
total_pixel=img_h*img_w
histogram=np.zeros(256)

for i in range(img_h):
    for j in range(img_w):
        x=img[i][j]
        histogram[x] +=1

normal_histogram = histogram/total_pixel
plt.plot(normal_histogram)
plt.show()


cdf = normal_histogram
s = normal_histogram
sum=0.0
for i in range(256):
    sum = sum + cdf[i]
    cdf[i] = sum
    s[i] = round((L-1)*cdf[i])

for i in range(img_h):
    for j in range(img_w):
        x=img[i][j]
        equalized_img[i][j]=s[x]
        
plt.figure(figsize=(6,6))
plt.imshow(equalized_img, cmap='gray', vmin=0, vmax=255)
plt.title("equalize")
plt.axis('off')
plt.show()
plt.hist(equalized_img.ravel(),256,[0,256])
plt.show()

pdf=np.zeros(256)
for i in range(img_h):
    for j in range(img_w):
        x=equalized_img[i][j]
        pdf[x] +=1
pdf = pdf/total_pixel

plt.plot(pdf)
plt.show()

