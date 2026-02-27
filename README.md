![Inception Architecture](assets/inception.png)

# Inception architecture from scratch

## About architecture
- Inception(GoogLeNet) is the winner of the ‘ImageNet Large Scale Visual Recognition Competition’ (ILSVRC)-2014, while showing significant improvement over ZFNet (2013 winner), and AlexNet(2012 winner) and has relatively lower error rate compared to another sate-of-the-art model VGGNet(1st runner up of 2014 competition).

![Inception error rate](assets/error.png)
- In the paper, ‘Going deeper with convolutions’, the authors of the GoogLeNet architecture, explained their Inception v1(GoogLeNet) model in details.

### How 1 X 1 convolution helps to reduce computational parameters?
- The main challenge in the Inception module is that stacking multiple convolutions (especially large ones like 5x5) on top of high-dimensional input is computationally expensive. The 1x1 convolution solves this through a technique called Dimension Reduction or Bottleneck Layer: 
    - Acting as a Bottleneck: Before applying expensive 3x3 or 5x5 convolutions, a 1x1 convolution is used to reduce the number of input channels (depth). This "shrinks" the data volume while preserving important cross-channel information.
    - Reduced Multiplication: By decreasing the depth of the input, the subsequent large filters have fewer parameters to multiply with, leading to a massive drop in floating-point operations (FLOPs).
    - Adding Non-Linearity: Each 1x1 convolution is followed by a ReLU activation, allowing the model to learn more complex patterns without significantly increasing the model's weight.