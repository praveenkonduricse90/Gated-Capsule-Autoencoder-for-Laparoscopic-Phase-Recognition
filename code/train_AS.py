
def main():
    import cv2
    import glob
    import numpy as np
    import os                         
    label=[]
    data=[]                
    path="Dataset1/Anatomical_Structures/training/"
    files_and_directories = os.listdir(path)
    for i in files_and_directories:
        file=path+"//"+i              
        path1=os.listdir(file)    
        for j in path1:
                imagepath=file+"//"+j       
                if ".jpg" in imagepath :
                        if "Colon" in imagepath:
                                label.append(0)
                        elif "Liver" in imagepath:
                                label.append(1)
                        elif "Ovary" in imagepath:
                                label.append(2)
                        elif "Oviduct" in imagepath:
                                label.append(3)
                        elif "Uterus" in imagepath:
                                label.append(4)
                        
                        n= cv2.imread(imagepath)
                       # Convert to grayscale.
                        gray = cv2.cvtColor(n, cv2.COLOR_BGR2GRAY)
                    ############## circular Hough transform for localisation ################ 
                       # Blur using 3 * 3 kernel.
                        gray_blurred = cv2.blur(gray, (3, 3))
                         
                       # Apply Hough transform on the blurred image.
                        detected_circles = cv2.HoughCircles(gray_blurred, 
                                           cv2.HOUGH_GRADIENT, 1, 20, param1 = 50,
                                       param2 = 30, minRadius = 1, maxRadius = 40)
                        #noisy removal 
                       # Draw circles that are detected.
                        if detected_circles is not None:
                         
                           # Convert the circle parameters a, b and r to integers.
                            detected_circles = np.uint16(np.around(detected_circles))
                         
                            for pt in detected_circles[0, :]:
                                a, b, r = pt[0], pt[1], pt[2]
                         
                               # Draw the circumference of the circle.
                                cv2.circle(n, (a, b), r, (0, 255, 0), 2)
                         
                               # Draw a small circle (of radius 1) to show the center.
                                cv2.circle(n, (a, b), 1, (0, 0, 255), 3)
                    ########################## Daugman’s rubber sheet model is used for image normalisation ##############               
                        def daugman_normalizaiton(image, height, width, r_in, r_out):       # Daugman归一化，输入为640*480,输出为width*height
                            thetas = np.arange(0, 2 * np.pi, 2 * np.pi / width)  # Theta values
                            r_out += r_in
                           # Create empty flatten image
                            flat = np.zeros((height,width, 3), np.uint8)
                            circle_x = int(image.shape[0] / 2)
                            circle_y = int(image.shape[1] / 2)
                            norm_img = np.zeros((800,800))
                            final_img = cv2.normalize(image,  norm_img, 0, 255, cv2.NORM_MINMAX)
                            cv2.destroyAllWindows()
                       
                            for i in range(width):
                                for j in range(height):
                                    theta = thetas[i]  # value of theta coordinate
                                    r_pro = j / height  # value of r coordinate(normalized)
                       
                                   # get coordinate of boundaries
                                    Xi = circle_x + r_in * np.cos(theta)
                                    Yi = circle_y + r_in * np.sin(theta)
                                    Xo = circle_x + r_out * np.cos(theta)
                                    Yo = circle_y + r_out * np.sin(theta)
                       
                                   # the matched cartesian coordinates for the polar coordinates
                                    Xc = (1 - r_pro) * Xi + r_pro * Xo
                                    Yc = (1 - r_pro) * Yi + r_pro * Yo
                       
                                    color = image[int(Xc)][int(Yc)]  # color of the pixel    
                                   
                            return final_img  # liang        
                       
                        image_nor =  daugman_normalizaiton(gray_blurred,60, 360, 5, 55)
                       
                        image_nor_output = image_nor.reshape((-1,3))
                    ################################################ KMean Clustering #############################
                      
                       # Convert to float type
                        pixel_vals = np.float32(image_nor_output)
                      
                       #the below line of code defines the criteria for the algorithm to stop running,
                       #which will happen is 100 iterations are run or the epsilon (which is the required accuracy)
                       #becomes 85%
                        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.85)
                        
                       # then perform k-means clustering wit h number of clusters defined as 3
                       #also random centres are initially choosed for k-means clustering
                        k = 10
                        retval, labels, centers = cv2.kmeans(pixel_vals, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
                        
                       # convert data into 8-bit values
                        centers = np.uint8(centers)
                        segmented_data = centers[labels.flatten()]
                        
                       # reshape data into the original image dimensions
                        segmented_image = segmented_data.reshape((image_nor.shape))
                    ########################################### Local Binary Patterns #############################
                       #the local binary pattern (LBP) to extract texture information
                       # import the necessary packages
                        from skimage import feature
                        import numpy as np
                         
                       # define the parameters of the Local Binary Patterns
                        numPoints = 24
                        radius = 3
                         
                       # extract the histogram of Local Binary Patterns
                        lbp = feature.local_binary_pattern(segmented_image, numPoints, radius, method="uniform")
                        (hist, _) = np.histogram(lbp.ravel(), bins=range(0, numPoints + 3),range=(0, numPoints + 2))
                         
                       # optionally normalize the histogram
                        eps = 1e-7
                        hist = hist.astype("float")
                        hist /= (hist.sum() + eps)
                        #pip3 install mahotas
                        import mahotas
                        hist = mahotas.features.lbp(segmented_image, 3, 24);hist=gray
                       
                    ############################################## Average Spectrum ##############################
                       
                        import numpy as np
                        from scipy.signal import spectrogram, hanning
                       
                        M=1080
                        NFFT = M
                        win = hanning(M)
                        overlap = 0.5
                        overlap_samples = int(round(M*overlap)) # overlap in samples
                        t, f, S = spectrogram(segmented_image,window=win,nperseg=M,noverlap=overlap_samples,nfft=NFFT);avg_S = np.mean(S,axis=1);avg_S=gray
                       # Compute average spectrum
                    ####################################### Best Feature ##############################
                        import improved_cuckoo_search as cs
                       
                        feature_selection = cs.improve_cuckoo_search(hist);feature_selection = cs.improve_cuckoo_search(avg_S)
                        data.append(feature_selection)
                    
                    ########################## Classifiers ###########################################
                    
    data=np.load("Traindata/Traindata1.npy")  
    label=np.load("Traindata/Trainlabel1.npy")
    
    #Classifier
    import Classifier
    train_model=Classifier.FrCNN("Traindata/Traindata1.npy","Traindata/Trainlabel1.npy","models/AS",5)                   
    train_model.train()

if __name__ == '__main__':
    main()






