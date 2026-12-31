---
title: "Quantisation for Integer Arithmetic"
date: 2026-12-31
description: An intuitive mathematical introduction to quantising machine learning models for integer arithmetic.
categories: [educational]
tags: [deep-learning, mathematics]
math: true
media_subpath: /assets/img/posts/quantisation-for-integer-arithmetic/
---

## Preamble
The Achilles' heel of getting into machine learning as a junior researcher is the limited access to the hardware needed to train larger models (especially in this market). As a result, I've become heavily interested in inference engineering: the art of optimising trained models to run efficiently within hardware constraints. Fortunately, MIT's HAN Lab has been publicly releasing their [TinyML course](https://hanlab.mit.edu/courses/2026-fall-65940), which has been an invaluable introduction to emerging research in efficient machine learning. So, I'd like to discuss **one of the most mathematically fascinating topics covered in this course: integer quantisation**.


## What is Integer Quantisation?
Nowadays, machine learning models contain millions, billions, or even trillions of numberical values learnt from training, called "weights". Each weight is stored using a certain number of bits, and in short, more bits means more precision but also higher memory consumption. When training a model, we prefer high-precision weights as "floats" (a number format that can represent decimal values), as they allow the model to make smaller changes that can lead to better performance. That being said, not all weights need this level of precision, so we can reduce the memory required by reducing the number of bits used to represent each value. **This is what quantisation is: reducing numerical precision for efficiency gains**.

However, hardware support for floats below 16 bits is generally limited. If we want to go lower, we could represent our numbers as integers. This can also work in our favour, as many processors may have hardware designed for faster arithmetic using integers.

So, if integers are the end goal, why not also train the model using high-precision integers from the beginning to avoid complicated transformations? The main reason is training relies on calculus to make small adjustments to the weights, which is difficult to do with discrete integers. 

>**In summary:** The aim is to train data on a model with high-precision floating-point weights, and then represent them as integers for inference.
{: .prompt-tip }


## The Building Blocks of ML models
Deep learning models are designed using a chain of layers, where each layer performs a specific type of computation. Each layer attempts to learn (often abstract) features from the data output of the previous layer, and then passes the results of each computation to the next layer. This repeats until the final layer of the model produces the desired output. The data between layers are known as "activations".

As well as storing weights, machine learning models perform many calculations to transform input data and learn patterns. Rather than evaluating each equation independently, linear algebra is used to perform multiple linear equations simultaneously. These are done by operating on tensors, which are multi-dimensional arrays of numbers that represent the data used in computations.

For our purposes, we will focus on the matrix, which is a two-dimensional tensor. A common operation involving matrices is matrix multiplication, which is comes up alot in many machine learning computations as they are heavily optimised for modern processors. 

![Tensors](tensors.webp)
_Figure 1: Different types of tensors. [source](https://www.geeksforgeeks.org/python/introduction-tensor-tensorflow/)._


## Applying Integer Quantisation
For this section, we will task ourselves with representing `float32` (floating point format with 32 bits) values in `int8` (integer format with 8 bits) with as much numerical accuracy as possible. This means we need a way to map from floating-point values to integers and back again. A common approach to quantisation is to find the range of float values in the tensor, and map it to the range of available integer values (in this case, from $[-128,127]$). 

![Float to Integer](float-to-integer.webp)
_Figure 2: Mapping from float values to integers. [Source](https://www.dropbox.com/scl/fi/1yvbg0dqcysee8hf61hjr/Lec05-Quantization-I.pdf?rlkey=kaxx0x1m67ruecnm07gtm6d78&st=xb9raxr5)._

This is done from the formula:

$$
R \approx s(Q - z)
$$

In our case:
- $R$ is the original tensor of `float32` values.
- $Q$ is a tensor of quantised `int8` values.
- $z$ is the zero-point, a single `int8` value that shifts the centre of the distribution of the quantised values to the dequantised values. 
- $s$ is the scale, a single `float32` value that scales the spread of the distribution from quantised values to dequantised values.

Let's compare memory sizes. Using a $3 \times 224 \times 224$ image in `float32`:

$$
3 \cdot 224 \cdot 224 \cdot 32 \, \text{bits} = 4{,}816{,}896 \, \text{bits} = 588 \, \text{KB}
$$

However, using quantisation to `int8`:

$$
\underbrace{3 \cdot 224 \cdot 224 \cdot 8}_{\text{quantised values}} 
    + \underbrace{32}_{\text{scale}} 
    + \underbrace{8}_{\text{zero-point}} \, \text{bits} 
    = 1{,}204{,}264 \, \text{bits} = 147.005... \, \text{KB}
$$

Roughly a 4x reduction in memory.

<details>
<summary><b>Example problem</b></summary>   
<div class="details-content" markdown="1">
Here's an example problem of finding the scale and zero-point of a vector (1D tensor) in floating-point format, and then converting to `int8` via quantisation. For the vector:

$$
[-21.5, -13.8, 1.1, 3.1, 3.12, 6.4, 42.25]
$$

There are multiple formulas to find the scale and zero-point, but we'll perform the simplest approach. Again, `int8` ranges between $[-128, 127]$:

$$
s = 
    \frac{r_{max} - r_{min}}{q_{max} - q_{min}} =
    \frac{42.25 - (-21.5)}{127 - (-128)} =
    0.25
$$

$$
z = 
    \text{round} \left( q_{min} - \frac{r_{min}}{s} \right) = 
    \text{round} \left( -128 - \frac{-21.5}{0.25} \right) =
    -42
$$

$$
\begin{aligned}
Q 
    &= \text{round} \left( \frac{R}{s} + z \right) \\
    &= \text{round} \left( \frac{[-21.5, -13.8, 1.1, 3.1, 3.12, 6.4, 42.25]}{0.25} - 42 \right) \\
    &= [-128,-97,-38,-30,-30,-16,127]
\end{aligned}
$$

Note that if we convert back, we do not get the original result due to rounding error:

$$
\begin{aligned}
R 
    &\approx s(Q - z) \\
    &= 0.25 \cdot ([-128,-97,-38,-30,-30,-16,127] + 42) \\
    &= [-21.5,-13.75,1,3,3,6.5,42.25]
\end{aligned}
$$

</div>
</details>

This varies in accuracy depending on the range; a larger range means we need to make larger adjustments to round to the nearest integer. Depending on whether outliers exist, it can be appropriate to shift the range of values to be smaller to allow for better precision. 

Another approach is applying quantisation at different levels. We've seen "per-tensor quantisation" where a single scale and zero-point is used for the whole tensor. However, we can divide this tensor into subtensors, where each subtensor is assigned its own scale and zero-point, such as "per-channel quantisation". This allows each subtensor to better fit to a distribution with the trade-off being a tiny uptick in memory usage to store the extra scale and zero-point values. For simplicity, the following mathematical explanations will use per-tensor quantisation.


## Quantised Matrix Multiplication
We begin with the basic equation for matrix multiplication:

$$
Y = WX
$$

Where $X$ represents the input activations, $Y$ is the output activations, and $W$ is the weights. As shown in the previous section, we can rewrite these matrices using per-tensor quantisation:

$$
s_Y(Q_Y-z_Y) = s_W(Q_W-z_W) \cdot s_X(Q_X-z_X)
$$


Here's where we introduce **assumption #1**: In almost all cases, the weights are typically centred around zero, meaning there's no need to specify a zero-point for the weights. We can then set $z_W=0$, leaving us with:

$$
s_Y(Q_Y-z_Y) = s_W Q_W \cdot s_X(Q_X-z_X)
$$

Expanding and rearranging using standard algebra gives us:

$$
\begin{aligned}
	s_Y(Q_Y-z_Y) 
        &= s_W s_X Q_W (Q_X-z_X) \\
		&= s_W s_X (Q_WQ_X - z_X Q_W) \\
    Q_Y-z_Y
        &= \frac{s_W s_X}{s_Y} (Q_W Q_X - z_X Q_W) \\
	Q_Y 
		&= \frac{s_W s_X}{s_Y} (Q_W Q_X - z_X Q_W) + z_Y
\end{aligned}
$$

Notice that when we use this equation for inference, all values are constant except for $Q_X$, which represents the input data passed into the layer. Thus, we have defined a function where given any quantised input $Q_X$, we can find the quantised output $Q_Y$. 

One last step we will do for convenience is define $Q_{\text{bias}} := -z_X Q_W$, leaving us with:

$$
Q_Y = \frac{s_W s_X}{s_Y} (Q_W Q_X + Q_{\text{bias}}) + z_Y
$$

We now have rewritten matrix multiplication in terms of their quantised values. However, we haven't yet achieved our goal of performing all arithmetic using integers. The remaining issue is the scaling factor $(\frac{s_W s_X}{s_Y})$, which are all floating-point values. So, how can we represent this multiplication using integers instead?

## Float Multiplication Using Integers

This will be lengthy, but I think it's important to build the reasoning behind this calculation, mostly because here is where it gets good!

### Initial Idea
We will define the "multiplier" as $m:=\frac{s_W s_X}{s_Y}$. This is where we reach **assumption #2**: Empirically, the value of this multiplier $m$ usually ranges between 0 and 1, excluding the exact endpoints 0 and 1. Because we can guarantee this range, an initial idea may be to reapply what we learnt from converting float to integer in the [previous section](#applying-integer-quantisation); map the range of floats to the possible range of integers. For example, let $m_{i16}$ be our target integer in 16-bits unsigned (only positive integers), or `uint16`. Since the range of values for `uint16` is $[0, 65535]$, we could represent $m$ as:

$$
m_{i16} = \text{round}(m \cdot 65535)
$$

Now the arithmetic can be:

$$
Q_Y \approx (m_{i16} \cdot (Q_W Q_X + Q_{\text{bias}})) \mathbin{//} 65535 + z_Y
$$

Notice how finding $Q_Y$ no longer requires our floating-point multiplier $m$, we can completely discard it and use the integer multiplier $m_{i16}$ for calculating from here on out. This does mean we have to scale back down to a lower number after multiplying by the accumulator (the $(Q_W Q_X + Q_{\text{bias}})$ part), so we use integer division ($\mathbin{//}$). This is the same as regular division, except any decimal components after division are rounded down to the nearest integer.

Now this is pretty close to the right idea, but there are improvements we can make.

### The Power of Bitwise Operations
Firstly, we could make this operation faster by using bitwise operations. In short, computers represent numbers in binary, which means all calculations are also done in binary. One operation that is exceedingly fast is multiplying or dividing by powers of 2, see if you can guess why...


$$
7 \equiv 111 \qquad
16 = 2^4 \equiv 1000 \qquad
7 \cdot 16 \equiv 111 \cdot 1000 = 111000
$$

$7 \cdot 16$ is be easy to do mentally, but in binary, its similar like multiplying by powers of 10, simply add the number of zeroes according to the power of 10. The same applies for division, except we remove the zeroes. Computers do exactly this under the hood, and they are called bit shifts. Therefore it'd be much faster initialise our integer multiplier before inference as:

$$
m_{i16} = \text{round}(m\cdot2^{15})
$$

And now, the arithmetic becomes:

$$
Q_Y \approx m_{i16} \cdot (Q_W Q_X + Q_{\text{bias}}) \gg 15 + z_Y
$$

Now we are applying a right bit shift ($\mathbin{//}$) by 15 digits, which is the same as dividing by $2^{15}$, but faster! 

### Improving Multiplier Representation
Another problem with the current representation of the multiplier is that it loses accuracy when we work with much smaller numbers. For example, $1\times10^{-6}$ (0.000001) and $1\times10^{-10}$ will both round to zero when converting to $m_{i16}$. Although these individual errors seem insignificant, when they appear repeatedly across multiple layers, they compound through subsequent computations, causing the overall error in the final output to become much larger. To fix this, we need to preserve their magnitude.

Here's the trick (and the most complicated part, stay with me here!). We will represent the multiplier with two numbers, $m_0$ representing the significant figures, and $n$ representing the exponent. To find these numbers, we multiply $m$ by 2 as many times as we need such that it lies between 0.5 and 1, excluding 1. For example:

$$
m = 0.125 = (0.125 \cdot 2) \cdot 2^{-1} = 0.25 \cdot 2^{-1} = (0.25 \cdot 2) \cdot 2^{-2} = 0.5 \cdot 2^{-2} = m_02^{-n}
$$

Therefore $m_0=0.5$ and $n=2$. For an extreme example:

$$
m = $1\times10^{-10} = 0.858... \cdot 2^{-33} = m_02^{-n}
$$

This allows us to preserve the magnitude in the value of $n$. To use this for integer arithemtic, we use $m_0$ to get our integer multiplier:

$$
m_{i16} = \text{round}(m_0\cdot2^{15})
$$

And then increase our bit shift by $n$.

$$
Q_Y \approx m_{i16} \cdot (Q_W Q_X + Q_{\text{bias}}) \gg (15 + n) + z_Y
$$

And that's our result!

<details>
<summary><b>Optional further improvement</b></summary>   
<div class="details-content" markdown="1">
The last improvement worth noting is the floor property for integer division and right bit shifts. Observe:

$$
\frac{23}{2^3} = 2.875 \qquad 23 \mathbin{//} 2^3 = 2 \Leftrightarrow 23 \gg 3 = 2 \\
\frac{-23}{2^3} = -2.875 \qquad -23 \mathbin{//} 2^3 = -3 \Leftrightarrow -23 \gg 3 = -3
$$

Again, integer division or a right bit shift causes the number to round down to the next closest integer. However, 2.875 is closer to 3, so it would be nicer if we could round up or down to whatever is the closest integer. The trick is to shift the threshold such that the "round down" operation functions exactly the same as general rounding. 

When we round to the nearest integer, we see if the decimal component is 0.5 or greater, and if so, we increase whole number component by 1. We can achieve this by adding 0.5 before rounding down. To generalise, If we want to divide by $2^n$ and then round to the nearest integer, we can add by half of the divisor ($2^{n-1}$):

$$
\frac{23 + 2^2}{2^3} = 3.375 \qquad 23 + 2^2 \mathbin{//} 2^3 = 3 \Leftrightarrow 23 + 4 \gg 3 = 3
$$

To apply this to our final equation, add $2^{14+n}$ before right bit shifting by $15+n$:

$$
Q_Y \approx (m_{i16} \cdot (Q_W Q_X + Q_{\text{bias}}) + 2^{14+n}) \gg (15 + n) + z_Y
$$

</div>
</details>


## Extension for Affine Transformations

We're almost done, and it's the easiest part. Most computational-heavy layers include a "bias" matrix:

$$
Y = WX + B
$$

We now also apply per-tensor quantisation to the bias parameter:

$$
\begin{aligned}
    s_Y(Q_Y-z_Y) 
        &= s_W Q_W \cdot s_X(Q_X-z_X) + s_B(Q_B-z_B) \\
        &= s_W s_X(Q_W Q_X - z_X Q_W) + s_B(Q_B-z_B)
\end{aligned}
$$

Because we have the freedom to choose any scale or zero-point for the bias term, we can simplify calculations by letting $s_B = s_W s_X$ and $z_B = 0$:

$$
\begin{aligned}
    s_Y(Q_Y-z_Y) 
        &= s_W s_X(Q_W Q_X - z_X Q_W) + s_W s_X Q_B \\
        &= s_W s_X(Q_W Q_X + Q_B - z_X Q_W) \\
    Q_Y 
		&= \frac{s_W s_X}{s_Y} (Q_W Q_X + Q_B - z_X Q_W) + z_Y
\end{aligned}
$$

This becomes the same result we had before by updating $Q_{\text{bias}} := Q_B - z_X Q_W$.

$$
Q_Y = \frac{s_W s_X}{s_Y} (Q_W Q_X + Q_{\text{bias}}) + z_Y
$$

## References
- [Quantisation and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877)
- [MIT TinyML Course, Lecture 05](https://www.youtube.com/watch?v=Qg_3N8pdK9s)
- [ApXML Quantisation Course, Quantisation Schemes](https://apxml.com/courses/practical-llm-quantization/chapter-1-foundations-model-quantization/symmetric-asymmetric-quantization)
- [google/gemmlowp Quantisation Docs](https://github.com/google/gemmlowp/blob/master/doc/quantization.md)

Questions or feedback? Connect with me on [LinkedIn](https://www.linkedin.com/in/blakebodycote2/) if you'd like to discuss more.
