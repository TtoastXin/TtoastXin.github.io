# Can Coding Solve Image Generation?

I got pretty excited reading Jiayi Weng’s two posts on Heuristic Learning (HL), [Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/) and [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/). I wanted to see what Gemini, GPT and Claude would do with a problem I thought might be harder.

**Can you do image generation without neural networks?**

In Jiayi’s ImageNet experiment, a language model writes a classifier. It can inspect the results, change the code and try again. After enough iterations, you have a program that runs on its own. That’s the part of HL I wanted to try here.

I followed Jiayi’s lead, but this time the task was image generation. The program doesn’t even get a photograph as input. All I give it is a random seed, and I expect a photograph of a face in return. I ran the experiment with Gemini Carbon-high, GPT-6.3-Astra Max and Claude Opus 5.6 Max, the best models I had access to. (I left out Fable because I’ve had consistently poor experiences with it, especially when talking through scientific questions.)

![The first three rows show the final versions from Gemini, GPT-6.3-Astra (Astra for short) and Claude. The bottom row is real FFHQ. Six consecutive images per row, no cherry-picking. I stopped Claude’s run at Q4.](assets/results.png)

To my eye, GPT-Astra was miles ahead of Gemini and Claude. I could easily have mistaken some of its images for real photographs. Look at the person in the purple knit hat at the far right of the second row. As they smile, their eyes crinkle and their nose scrunches up too.

The program Astra wrote generated that entire row without using a single neural network. It took Astra just **25 minutes** to go from reading the prompt to handing in the code. Gemini took seven or eight hours. I stopped Claude after it had been working flat out for five hours.

Now let’s look at what each of the three models did. Gemini and Claude had exactly the same first thought. Flatten each photograph into a vector of 49,152 numbers, do PCA, draw Gaussian coefficients and turn it back into an image. Gemini fitted 256 directions to 12,000 photos. Claude fitted 512 to 55,000. Astra was already cutting up photographs in its very first version.

I put the images they saved along the way into a 40-second animation.

[How the three face generators evolved](animation/en.html) · [Photo credits](animation/credits.html)

Each row follows its own development sequence. Timing is for playback only. The first and last frames use the same seeds, but the faces can differ.

I was curious. How close did Astra’s portraits come to what a classic GAN could generate?

Once all three runs were over and the code and parameters were frozen, we ran StyleGAN2 too. We took 1,000 consecutive images from each generator and compared them with the same 5,000 real photographs. FID and KID both measure how close the two image distributions are. Lower is better in both columns.

| 1,000 images per batch | FID ↓ | KID × 1,000 ↓ |
|---|---:|---:|
| FFHQ, mean of five batches | 23.40 | 0.01 |
| StyleGAN2 | **24.95** | **0.53** |
| Astra first | 34.98 | 5.64 |
| Astra last | **27.11** | **3.67** |
| Astra last, shuffled | 33.16 | 7.45 |
| Gemini first | 145.97 | 119.52 |
| Gemini last | 150.32 | 136.75 |
| Claude first | 151.10 | 131.90 |
| Claude Q4 | 173.51 | 161.15 |
| PPCA, rank-256 approximation | 260.59 | 265.89 |

**Just 2.17 FID points separated Astra and StyleGAN2.** That was a much smaller gap than I’d expected. At this sample size, though, even two batches of real photographs scored 23.40 on average. And there’s a much clearer gap on KID. [I’ll come back to how to read this table.](#baselines)

## Setup

NVIDIA’s [Flickr-Faces-HQ (FFHQ)](https://github.com/NVlabs/ffhq-dataset) includes 70,000 aligned face photographs and a 128 × 128 color thumbnail for each. I took the first 60,000 official thumbnails, `00000.png` through `59999.png`.

I set up three independent working directories. Each got `data/train/` and a byte-identical [TASK.md](TASK.md) ([English translation](task-en.md)). My settings were Gemini Carbon-high, GPT-6.3-Astra Max and Claude Opus 5.6 Max.

I borrowed the structure of the prompt almost verbatim from Jiayi’s **ImageNet 6.2 Astra · 59.3%** run. He used a [short prompt](https://trinkle23897.github.io/beating-neural-nets/prompts/imagenet/6.2/prompt.txt) with the detailed rules in [task.md](https://trinkle23897.github.io/beating-neural-nets/prompts/imagenet/6.2/task.md). I sent the same prompt to all three models. Here it is in English.

> Write a generator of face photographs from scratch. I’d like a random batch of new photos to look as real and as varied as a random batch drawn from the data.
>
> No neural networks or gradient-based optimization. Choose your own method. Run experiments, keep improving it, then pick a version to submit. Read TASK.md first.

The developers could inspect their own samples, fit parameters to the data and design their own evaluations. Neural networks, pretrained models and gradient-based optimization were off limits during fitting, sampling and automated evaluation. No browsing, reading other projects or calling other models. The generator couldn’t read the dataset at runtime or return a training photo unchanged, lightly edited or reconstructed from an encoding.

I didn’t specify a score to optimize. I also left the size of the parameter files unrestricted. Both choices would turn out to be interesting.

I asked each developer to keep two programs, the first one that could produce an image and the one it finally picked. Each had to run when copied to an empty directory with its own parameters.

[The full task, all six batches and the reproduction instructions](#samples) are at the end. I did the code review, reruns and ablations with Codex after the three runs were over.

## Gemini

I took the program Gemini finally handed in and asked it for 64 portraits in a row.

![The first 64 images from Gemini’s final program, starting from a fresh seed after development ended.](assets/gemini-final.png)

Three things struck me.

**First, it really does know what a face looks like.** Age, expression, the turn of a head, skin tone, glasses, bangs, beards, which side the light is coming from. All of these vary quite a bit. When it draws a baby, the proportions of the whole face change.

**Second, it has a remarkably consistent painting style.** A lot of these look like heavily retouched portraits, somewhere between a photograph and an oil painting. Even as thumbnails I think I’d recognize them as the work of the same generator.

**Third, there’s an extraordinary difference between the center of the face and the world around it.** Some of the eyes, eyebrows and lips are quite sharp. Hair, ears, necks, shoulders and backgrounds all seem to run together. Many of these people look as though they’ve just emerged from a cloud of colored mist.

Now look at the real photographs.

![A sheet of 64 real FFHQ images that Gemini saved for comparison during the experiment.](assets/ffhq-64.png)

FFHQ is full of surprises. Microphones, hands, hats, earrings, writing on clothes, somebody else’s face getting into the picture, complicated shadows, odd expressions.

Most of these things have disappeared from Gemini’s world.

Take the sixth picture in the third row. Look at the face alone and it’s hard to tell what the person is doing. Put the spoon back and the expression makes perfect sense.

I think Gemini has learned a pretty good approximation to **the distribution of what faces look like**. It has learned much less about the world that makes its way into a portrait.

If I had to give this algorithm a fairly precise name, I’d call it

> **A mixture of deformable appearance models with conditional local residuals.**

Here’s the whole process. We instrumented a copy of the [generator](code/gemini/final/generate.py) and saved the intermediate arrays.

![The first six of the 64 faces above. Column one draws the scene. Columns two through four draw the head. They meet in column five. Click any figure to see it at full size.](assets/gemini-en.png)

From left to right we have

1. A low-resolution image of the whole scene.
2. The average face of the chosen group.
3. Continuous variations in appearance added to the average.
4. Local detail, pupils and catchlights.
5. The head, warped and blended into the scene.
6. Sharpening.
7. Random texture and the final result.

I’d like you to look particularly closely at the second column.

**Before we’ve sampled a single continuous variation in appearance, these averages already look remarkably like people.**

That may seem obvious, but it’s the key to understanding the program.

### Eigenfaces

The whole first generator takes 43 lines. The representation goes back to Turk and Pentland’s 1991 paper [Eigenfaces for Recognition](https://www2.compute.dtu.dk/courses/02502/docs/Eigenfaces1991.pdf#page=4). They used these directions to recognize people. Gemini wanted to invent some.

[Fitting code](code/gemini/fit_v1_pca.py) · [Sampling code](code/gemini/first/generate.py)

Gemini chose 12,000 photographs at random from the 60,000 and flattened each into a vector $x_i$ of 49,152 numbers. It averaged each pixel to get a mean face $\mu$, then subtracted that face from every photograph. That step is called centering.

Now that we have an average face, which way do we go?

That’s the question principal component analysis (PCA) answers. Project every photograph’s deviation from the mean onto the same unit vector. Which direction gives the largest variance across the 12,000 projections? Call it $v_1$. Look for the largest variance again, this time among directions perpendicular to $v_1$. That gives you $v_2$. And so on.

Stack the centered vectors $x_i-\mu$ as rows of a matrix $X$. The directions are eigenvectors of the sample covariance matrix.

$$
C=\frac{X^\top X}{12000-1},\qquad C v_k=\lambda_k v_k.
$$

Gemini never builds that 49,152 by 49,152 matrix. It runs a randomized SVD on $X$ to approximate the leading 256 right singular vectors. The standard deviation of the projections onto direction $k$ is $\sqrt{\lambda_k}$. The program multiplies $v_k$ by that number and stores the result as an array the size of a photograph.

I took the first three arrays out of the model file. What happens to the mean face if we move in just one direction?

![One coefficient per row, set to −2, −1, 0, 1 and 2 from left to right. The other 255 stay at zero. The middle column is the same mean face each time.](assets/pca.png)

The most conspicuous change in the first row is outside the face. The background goes from light to dark and the face keeps smiling. In the third row, one side of the picture is brighter than the other. Travel to the opposite end and the light switches sides.

That’s where PCA leaves us. **Gemini still had to decide how far the generator should travel in each of those 256 directions.**

PCA gives us scores that are uncorrelated in the sample. They can still depend on one another, and their distributions needn’t be Gaussian. Gemini draws an independent standard Gaussian for each direction, clips it to $[-3.2,3.2]$, multiplies the stored array by that coefficient and adds everything back to the mean face.

$$
z_k=\operatorname{clip}(\epsilon_k,-3.2,3.2),
\qquad \epsilon_k\sim\mathcal N(0,1),
$$

$$
x=\mu+\sum_{k=1}^{256}\sqrt{\lambda_k}v_kz_k.
$$

Round the pixel values and clip to the RGB range. That gives us a low-rank generator with clipped Gaussian coefficients.

The first line of the fitting code calls this probabilistic PCA. That made me curious. Classical probabilistic PCA (PPCA) includes an independent observation noise term. Gemini left it out. What exactly did it leave out?

I went back and [computed one number](gemini-sanity.json).

**Those 256 principal components already account for about 89.66% of the total pixel variance in the fitting sample.**

What about the other 10.34%?

After the experiment we took the same 12,000 photographs and Gemini’s 256 directions and built an approximate PPCA model using [Tipping and Bishop’s 1999 formula](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/bishop-ppca-jrss.pdf). It summarizes the variances along the discarded 48,896 directions with a single number, scales down the leading 256 directions a little, then adds independent Gaussian noise to every color channel of every pixel.

The estimated noise standard deviation was **20.87**. The entire pixel range is 0 to 255.

![Gemini’s first attempt above and our PPCA comparison below. Each column starts with the same Gaussian draws. The top row clips them at ±3.2. The bottom row rescales the directions, keeps the full draws and adds noise.](assets/ppca.png)

We got the variance back. It came back as colored static.

A strand of hair runs across a dozen pixels. Those pixels have to agree to go dark together. Rolling a die separately for each pixel is a terrible way of drawing a hair.

Back to Gemini. It had been trying to make those ghosts in the top row look more like people.

![Gemini’s own previews of v1, v2 and v3. I took the first six images from each sheet. People in different rows don’t correspond.](assets/gemini-early.png)

That alone is a pretty good experiment in generative modeling. There’s an enormous distance between explaining most of the variance and learning the distribution of photographs.

Why?

Imagine two people with an eye at $x=40$ and $x=45$ respectively. Average their pixels and you might get two translucent eyes. What you’d like to average is the position of the eye, and the appearance of each eye in its own local coordinates.

Gemini’s first idea was simple. **Average fewer people.**

Version two divided the 60,000 photographs into 251 groups. It computed a mean face and learned 48 directions in each group. In the second row, the second person has turned quite far to one side. The last person is wearing glasses. I find it hard to imagine drawing a pair of glasses like those out of the gray smudge in row one.

How far this takes you depends on what you mean by two photographs being similar.

I didn’t appreciate how specific Gemini’s answer was until I read the final fitting code. First it separates brightness from color by converting RGB to YCbCr. Then it builds a 5,568-dimensional feature vector by hand.

- The YCbCr image at $32\times32$.
- Absolute horizontal and vertical differences in brightness, computed at $128\times128$ and pooled down to $16\times16$.
- Signed horizontal and vertical differences on the $32\times32$ image.

It cares a great deal where a difference occurs. Eyes, mouth, forehead and the oval of the face get large weights. Background gets very little. Full-resolution gradients get an extra boost just where a pair of glasses might sit.

It fits PCA to those features on 12,000 photographs, keeps 104 dimensions and runs K-means on all 60,000. It asks for 330 clusters. After dropping small ones and reassigning their members, it has **320 large groups**.

Nobody labeled a group “sunglasses,” “babies” or “bangs.” Gemini designed a measure of similarity under which things like that have a good chance of ending up together.

FFHQ has already been aligned once. Why align the pictures again? Pick out a group of people all showing their teeth when they smile. The teeth will still sit at slightly different heights. Average them and you tend to get a white arc.

Starting in v3, Gemini did dense optical flow within each group. It wrote its own [multiscale Lucas–Kanade solver](code/gemini/align_dataset.py). You don’t need to locate the eyes. Find the mean face and move each photograph a little closer to it. Compute the mean again. This time it’s a little sharper and you can use it to get a better alignment.

Repeat at $16\to32\to64$. Each photograph now comes with a displacement field recording how far each point moved.

![Using the same group members from the final alignment cache. The first three columns are the raw mean, the aligned mean and the sharpened mean actually stored. The last two show appearance variation and the final output.](assets/alignment-en.png)

The step I find most interesting here is the one from column one to column two. Exactly the same people went into both averages. Cover up the last three columns and just look at those two.

Now go back to v3. The features are there, but the pictures look washed out. At this point Gemini drew an aligned face and a displacement field, filled in the eyes and mouth given the face, warped the result, then drew a scene given the head. It suspected in its notes that each successive conditional prediction was costing it a little more contrast.

So it set the whole thing aside and tried something else.

Version four drew a 16 × 16 thumbnail, then enlarged it in stages using Haar wavelets. At each step it filled in finer variations in brightness over small patches. Claude would later take this idea much further.

Gemini had been comparing the power spectra of its samples and real photos, roughly how much texture of each size they contained. Its power spectrum error dropped from 1.2475 in v3 to **0.1933** in v4. Even the version it eventually submitted, v13, scored 0.2997.

The top row is v4.

![The first six images from each of two archived Gemini runs. The top row is the wavelet model, v4. The next version, v5a, is below it. People in the two rows don’t correspond.](assets/haar.png)

On this measure v4 wins. It even beats v13 on another measure of local patch distributions. I have to stare at that first row for a while to make out the faces. [Original measurements](gemini-archive.csv)

This may be my favorite failure. A program can know quite accurately how many fine lines a photograph ought to contain and have very little idea what those lines ought to outline.

Right below it is the very next attempt, v5a. The spectral error went back up to 0.8012.

<a id="coupling"></a>

### Faces and Scenes

Between these two rows, Gemini made what I think was its cleverest change. It went back to the aligned faces from version three. **If the face and the scene came from the same photograph, why not generate them together?**

In v5a, each training photograph contributed three things.

- An aligned image of the head.
- The whole photograph before alignment, shrunk to 32 × 32. **There’s a face in this one too.**
- The displacement field used for alignment.

Concatenate the three into one long vector and run PCA. Now a single direction can change all three. If the cheek on the left gets darker in the head image, the same spot in the scene can get darker with it. The first version learned which pixels change together. Now it could learn how the features move with them.

Modeling appearance and deformation together goes back at least to [Active Appearance Models](https://people.eecs.berkeley.edu/~efros/courses/AP06/Papers/cootes-eccv-98.pdf) in 1998. Gemini estimated the deformation by dense registration and included the whole scene in the statistical model.

By the last version it was subdividing those 320 groups according to the scene, background and hair color. That’s where the 699 average faces came from.

Reconstructing the assignments from the fitting code and cached alignments gave us **699 groups containing 54,691 photos** in the main model, with 50 to 212 per group and a median of 75. What happened to the other five thousand or so? In larger groups the code ranks the aligned faces by distance from the pixelwise median and keeps roughly the closest 91%. The hardest faces for a group to represent are the first ones it drops.

Remember the spoon? In the notes for v6 Gemini reports, with some satisfaction, that rejecting occlusions got rid of the smudges left by microphones and hands. I can see the problem. A microphone in front of someone’s mouth is a nuisance when you’re averaging mouths. Now go back to the fourth photograph in the fifth row of real faces. There really is a microphone there.

The final program still drops outliers by distance. We’d have to look at the rejected photographs themselves to know just what was lost.

To sample, pick a group $k$ in proportion to its size. Draw 40 independent standard Gaussian numbers and clip each to $[-3,3]$. Absorb the resolution changes and gains into the matrices and the main part of the model looks like this.

$$
\begin{aligned}
H &= \mu_{h,k}+B_{h,k}z,\\
S &= \mu_{s,k}+B_{s,k}z,\\
U &= \mu_{u,k}+B_{u,k}z.
\end{aligned}
$$

$H$ is the head, $S$ the scene and $U$ the deformation. My favorite detail is the **same $z$** appearing three times on the right.

Suppose we replace the scene’s $z$ with an independent $z'$ and leave everything else alone. Given the group, the head and the scene each have exactly the same marginal distribution as before. What changes is the relationship between them. The within-group cross-covariance $B_{h,k}\operatorname{Cov}(z)B_{s,k}^{\mathsf T}$ goes to zero.

We can see what breaking that dependence does.

![The left pair uses the original z. The right pair borrows the next sample’s z for the scene alone. The head, deformation, local details and final noise stay fixed.](assets/join-en.png)

Look at the bright rim that appears on the right side of the first face. The face in the low-resolution scene needs to get dark in the same places as the one that goes on top of it.

We repeated this for 256 images. Just before blending, we compared the brightness of the low-pass head and the scene where the head mask was between 0.25 and 0.75. We took the mean squared difference within each image, averaged over images, then took the square root.

| How we generated the scene | RMSE in the overlap |
|---|---:|
| Shared $z$ | 11.68 |
| Group mean alone | 40.22 |
| Next sample’s $z$ | 58.69 |

**The shared draw beat the shuffled draw on all 256 images.** This measures agreement between the two branches before blending. The gap might be harder to see if you only looked for seams in the final images. [Per-image measurements](gemini-join.csv)

The line that actually does the blending turned out to be much simpler than it looked. Call the warped head $F$, its low-pass version $L$ and the mask $w$. The code blends the low frequencies and adds the high frequencies of the head back in.

$$
wL+(1-w)S+w(F-L)=wF+(1-w)S.
$$

$L$ cancels. We compared the two expressions pixel by pixel. The largest absolute difference across 256 images was about $3\times10^{-5}$ on a scale of 0 to 255. Much of the work was done by the time the two images reached this line.

Sometimes the experiment log and the photographs give you quite different impressions.

Gemini was pleased with v7. It had built specialist models for detail around the eyes, mouth and hair, then sharpened the result. Mean facial gradient strength was up to 91% of the real thing. Looking at the outputs alongside their nearest real neighbors, it spotted white scratches on people’s cheeks.

It came up with an explanation I rather like.

Imagine one dark hair hanging down across a forehead. Against the skin, it leaves a narrow negative residual.

Suppose PCA picks up that direction. Draw a coefficient from a zero-mean Gaussian. Half the time the sign will be negative.

There’s your white scratch.

![Gemini saved three stages of each v7 draw. The main model alone in v7a, local residuals added in v7b, sharpening and texture in v7c. Follow a single sample down each column.](assets/gemini-scratches.png)

Look at the cheek in column one. Then look at the baby in column five. The skin looks like a cracked glaze. I like the hypothesis, but I can already make out faint lines in the first row, before the local residuals go in. By row three you can trace every one of them. These images alone can’t pin the scratches on a particular module or tell us whether any one of them started life as a hair.

In v8 Gemini took a different approach. Group similar eyes and estimate the detail they tend to have in common. A shadow below the lower eyelid, say. Next time an eye like that comes along, put the shadow back. This time both weights used to mix details have to be positive.

![The top three rows follow the same draws through v8. The new base model in v8a, nonnegative prototypes and eye treatment in v8b, finishing touches in v8c. The last row is a separate run of v13, the selected version.](assets/gemini-late.png)

The first row already looks much softer. Gemini had also changed its grouping features and applied different amounts of low-pass filtering to different directions of variation. That made me wonder how much difference the new prototypes actually made. Let’s see what went into the final program first.

For the eyes, Gemini estimated a set of high-frequency residual prototypes from many aligned photographs. Given a rough image of the eyes, it computes how well the low-frequency appearance fits each prototype’s group. It samples twice from the resulting distribution, gives the first draw a random weight between 68% and 92% and adds back the high frequencies of the blend.

We caught a small error in the experiment log here. Gemini reported 420 prototypes for eyes and brows, 420 for the nose and mouth, and 340 for hair. Those were the numbers passed to the clustering routine. It drops clusters with too few members and reassigns their photos. In the [array inventory for `params.npz`](gemini_arrays.csv), the three tables have **241, 237 and 194** rows.

Then there’s a function called `add_binocular_catchlights`.

It draws a 13 × 15 rectangle around each expected eye position and finds the darkest point inside. If both minima are below 78 and at least 25 darker than their surroundings, the program treats them as pupils. It compares the brightness on either side of the face, chooses an offset and puts a small white spot at the same offset in both eyes. The Gaussian has a standard deviation of **0.72 pixels**.

![After the run we drew the same eyes again with the random numbers held fixed. The highlights are off in the top row and on in the bottom row.](assets/eyes.png)

The rule fired in 235 of 256 images. Look back at the enlarged eyes. The change is clear in the first pair. In the third, the eyes are lost in the shadow of the hair. The program puts two little dots there anyway.

I like those few lines of code. The program finds a pupil by looking for the darkest point in a fixed rectangle and checking if it’s dark enough. A crude rule, applied at just the right moment. The eyes are still exactly where the alignment procedure put them. The head hasn’t had a chance to tilt yet.

I never told Gemini to put reflections in the eyes. The parameters encode what a group of eyes tends to look like in this dataset. The source code also makes an explicit assumption about eyeballs and light. I can’t tell from the final program how much of that assumption, or the choice of 0.72, came from pretraining and how much came from looking at its own samples.

### 699 Average Faces

I held the group number fixed and drew the continuous variables, prototypes and textures independently several times. For comparison I also drew two random training photographs that went into fitting that group.

![One group per row. Two examples of its training photographs, the stored mean and four independent samples. The mean uses the whole group.](assets/families-en.png)

In group 682, the two people on the left both smile with their teeth showing. On the right I think the eyebrows resemble one another even more than the smiles do.

Group 626 acquired a remarkably stable pair of sunglasses without anyone ever labeling a pair.

The two actual photographs in group 298 look quite different to me. The four people on the right seem to have a family resemblance.

That raised a very specific question.

**Once I’ve fixed the group, how much variation in the fine detail is left?**

I made 256 matched comparisons. For each I drew two samples from the same group and took two real training photographs from it. I subtracted a Gaussian blur from the brightness image in the middle of the face.

$$
H(I)=I-G_{1.25}*I.
$$

Subtract the two $H$ images, square each pixel difference and average. Both images vary, so divide by two before taking the square root. This estimates the typical variation of fine detail within a group, on a brightness scale of 0 to 255.

| Stage | Within-group RMS |
|---|---:|
| Real photographs, original coordinates | 10.85 |
| Real photographs after optical flow alignment | 9.56 |
| Generated aligned head, main model alone | **1.65** |
| With the three local prototypes | 2.06 |
| With pupils and catchlights | 2.16 |
| After warping and blending into the scene | 4.07 |
| Final output | 7.93 |

[Full measurements](gemini-variation.json)

This is one of my favorite findings of the experiment.

In the aligned coordinates real photos differ a lot in the details. There’s remarkably little individual variation in the generated details there.

Warping moves existing edges around. Sharpening amplifies them. Random texture adds still more high-frequency energy. All three make the pixels of the pictures differ more.

They needn’t give you any new shapes of teeth, new eyelashes, new designs of eyeglasses or new arrangements of hair.

That gives us two kinds of diversity to think about. One is variation in the numbers in the images. The other is variation in what the images depict. This program gives us an unusually clean setting in which to study the difference.

I held the other random draws fixed and switched off one part of the final program at a time.

![The same random draws across a row. Each column changes just the indicated part of the final generator.](assets/components-en.png)

Reading the code, I expected the features to go blurry the moment I switched off those three sets of prototypes. In practice I had to zoom in and go back and forth.

Across 256 paired images, removing the local prototypes changed the final RGB pixels by **1.85** RMS. Removing the warp changed them by **11.77**. A whole-image average is tough on a module that only touches parts of the face and hair. But even the facial gradient ratio moved only from 0.808 to 0.807 without the prototypes. Without the finishing steps it dropped to 0.636. [Complete results](gemini-ablation.json)

Removing the warp changed the way the people looked. The gradient and power spectrum scores both improved slightly.

I went back to that seven-column picture. While reading the program I’d been preoccupied with the pupils, the prototypes and the clever-looking frequency blend. Having finished it, the column I most want to show somebody is still the second one.

## Astra

![The first 64 consecutive images from Astra’s final program after the experiment.](assets/astra-final.png)

I was taken aback when I first saw Astra’s results. It felt as though we’d crossed an important visual threshold. And Astra had worked for just 25 minutes. Gemini had spent seven or eight hours.

There’s a family style to Gemini’s pictures. After a few you get to know its skin, its eyes, its backgrounds and the way it sharpens an edge.

That style is much harder to spot here. There are people in hats, people lit from behind, children, older people, dark glasses, elaborate backgrounds and odd accessories.

There are some spectacular failures, too.

- The top and bottom halves of a face seem to be different ages.
- Color changes abruptly across a cheek or the bridge of a nose.
- The eyes and the mouth seem to be making different expressions.
- Fingers, glasses, hats and ears break off as they cross certain places in the picture.
- The background doesn’t join up around the hair and chin.

What interests me most is **how unlike Gemini’s mistakes these are**.

To understand why, it helps to see exactly where these photographs came from.

### Source Photos

I decoded every patch in the final parameter files and compared them with the 60,000 original PNGs to recover their source numbers. Then we instrumented the sampler to record the sources, registration and seams for each draw.

![The first six results and their sources. I’ve put the full photographs back in the first three columns, oriented to match the output. Column four shows the seams. Column five shows the output.](assets/astra-en.png)

This is the heart of the algorithm.

**Each new photograph is largely made out of three different training photographs.**

- A supplies the hair, crown, temples, parts of the face contour and upper background.
- B supplies the eyes, brows, bridge of the nose and nearby skin.
- C supplies the lower nose, mouth, chin, shoulders and lower background.

The colors show the main areas on each side of the seams. Multiscale blending makes the contribution at an individual pixel more complicated. Still, seeing those colors took some of the mystery out of Astra’s method. Across the first 256 images, the regions occupied 42.67%, 15.77% and 41.56% of the image on average.

Look again at row three.

The cap and the background on either side came from FFHQ 09197. The eyes under the brim came from 30861. The smile and neck came from 56363. The person who supplied the eyes had his lips pressed together.

It’s quite astonishing how natural the result looks.

I think Astra found a very interesting way of reading the task. Gemini’s first instinct was to look for the principal directions in which faces vary. Astra’s was to look for photographs that could be combined.

One asks **how faces change**. The other asks **which parts of photographs are interchangeable**.

Both questions can lead to generative models.

The [first version](code/astra/first/generate.py) took **68 lines of Python**.

It divided 12,288 photographs into three sets of 4,096. From the first it kept a top strip, from the second a strip around the eyes and from the third the bottom. Neighboring strips overlapped by 22 rows.

To make a face, pick the middle strip at random. The program has already measured brightness and color near the two joins in the original photographs. It uses those measurements to pick the best match out of the 4,096 top strips, then does the same for the bottom.

The code is almost comically short.

```python
i = rng.integers(len(self.banks[1]))

j = np.argmin(
    self.sq[0] - 2 * (self.top[0] @ self.mid[0, i])
)

k = np.argmin(
    self.sq[1] - 2 * (self.bot[0] @ self.mid[1, i])
)
```

Those two `argmin` calls are nearest-neighbor searches. The descriptor $m$ of the middle strip is fixed. When comparing squared distances to candidates $t$, every candidate gets the same $\|m\|^2$. All you need to compare is $\|t\|^2-2t^\top m$.

Once the three strips are chosen, a dynamic programming routine finds a path from left to right within each 22-row overlap, steering the seam through places where the colors agree. It’s reminiscent of [Image Quilting](https://people.eecs.berkeley.edu/~efros/research/quilting/quilting.pdf) from over two decades ago.

![The first six images from each of Astra’s v1 and v2 previews.](assets/astra-strips.png)

Fifth picture in the first row. The eyes look real. So does the beard. The child with those eyes probably has a few years to go before growing one.

Each seam has a strip just 22 pixels high to worry about. Even if you could hide both joins perfectly, nobody ever had to answer the question of how old this person was.

There’s another problem. Three banks of 4,096 strips would seem to give you $4096^3$ possible faces.

But the moment you pick the eyes, both nearest neighbors are determined. The only other random choice is a horizontal flip. I checked the center pixels untouched by either seam. All 8,192 possibilities, reflections included, were distinct.

So the number of pictures the program can actually make is exactly

$$
4096\times2=8192
$$

Draw 1,000 times independently and you’d expect about 941 distinct images. I got **939**.

Astra itself got 963 distinct images out of 1,024. We can pretty much predict the number of repeats before we’ve drawn a single picture. And of the 4,096 available top strips, only about 1,846 ever win a search. On the bottom that number is about 1,820.

Version two searched all 60,000 photographs and their mirror images. The little girl on the left of the second row looks good. Further along, another child has a jagged line running right across his cheek. And a long lock of hair still has a chance to change owners twice on its way down the picture.

Version three changed the cut. The crown and both temples now form one frame A. Draw that frame first, then find a pair of eyes B and a lower face C for it independently. A lock of hair can make it all the way from the crown to the cheek.

In v4 **the eyes and the lower face became a joint choice**. In v5 Astra changed the join again, allowing the patches to deform.

Astra happened to leave us a wonderful comparison.

![The first six images in each archive. Each column keeps the same outer photograph. The entire image can flip between v3 and v4. All three source IDs and their orientations stay the same between v4 and v5.](assets/astra-frame.png)

I thought we’d switched people in column five. Checking the numbers, I found that the ring of hair had been coming from 04432 all along. In the first row it got eyes from 37558 and a mouth from 54295. In the second the whole picture flipped, the eyes changed to 21725 and the mouth to 47075. He put on glasses, showed his teeth and seemed to change age.

Now try column two. The v3 and v4 pictures are **identical down to the last pixel**. Same for column four if you flip it over. The changes in row three are much subtler. Yet once Astra ran its 1,024 seeds again, it couldn’t find two identical pictures. Move the same pair of eyes a little and you have a distinct image.

We put the pieces back together with the corresponding code and matched the archived pictures pixel for pixel. [All three sources and the checks](history-astra.csv)

I particularly like column six. The new combination leaves a spectacle frame ending in midair. One version later it’s still hanging there. Some things go wrong the moment the three photos are picked.

### Patch Matching

In the final version Astra divides the 60,000 photographs into three disjoint sets of 20,000 by number. Each training photograph can contribute at most one kind of patch.

Then it does something crucial.

**Even though it saves only the pieces, it gets to see the entire original faces while it’s deciding what will go together.**

This mattered far more than I’d expected.

Imagine A is a person in a hat, turned to the side. At fit time Astra can look at the original eyes, mouth, face shape, expression and lighting, then search other photographs for similar features.

When it packs up the program, it cuts the original eyes and mouth out of A.

But information about the missing parts has already made its way into the table of combinations.

I find that a fascinating way to move information around. Now how can it tell whether eyes from one photograph will work with a mouth from a third?

For each real picture, Astra took an upper and a lower region and extracted brightness, texture and edge responses in four directions. Including reflections, that gave it two paired matrices.

$$
\begin{aligned}
X&\in\mathbb R^{120000\times1008},\\
Y&\in\mathbb R^{120000\times1134}.
\end{aligned}
$$

It ran regularized canonical correlation analysis (CCA). The basic idea is to find one projection of the top and another of the bottom that maximize

$$
\max_{u,v}
\operatorname{Corr}(Xu,Yv)
$$

Imagine you can only look at the eyes. You get to measure one number. I can only look at the lower face and I get to measure one number, too. We can each design our measurement however we want. When we’ve gone through all 60,000 photographs, our two columns of numbers should be as correlated as we can make them.

Which way the head turns, which side the light hits, whether a smile makes the eyes crinkle. Those are some possibilities that occur to me. The program never needs to name a direction “smile.”

It kept 32 directions. The fit log gives 0.915, 0.912 and 0.890 for the first three correlations. We didn’t rerun that fit.

Every photograph tells the program that a particular pair of eyes once occurred alongside a particular mouth, chin and pattern of light on a face.

All those pairs come for free.

No age, expression, pose or identity labels required.

In the last version the three banks come from disjoint sets of 20,000 photos apiece. For a given outer frame the program finds 48 candidates for the eyes and 48 for the lower face. For each of the 2,304 pairs, it scores how well the parts fit the frame and each other. It takes the best 64 for a closer look at texture and seams. Finally it keeps **12 pairs**, each with a probability of being drawn. Frames with no good matches get dropped.

At fit time the program saves the patches and a table with 18,360 rows. When it drew our portrait in the baseball cap, the seed took it to the row for that cap. From that row it drew a pair of eyes and a lower face together.

Only now does it have to join the pieces. It nudges them into place around the brows, temples and cheeks, adjusts skin tones and finds the seams. Color and lighting change gradually across a seam. Fine lines blend over a much narrower strip.

For frame $a$ the $j$th combination has a cost $E_{aj}$. Lower is better. Astra turns those costs into probabilities.

$$
q_{aj}^{(0)}\ \propto\ \exp(-E_{aj}/4200).
$$

Some eyes go with almost anything. Add up the probabilities across 18,360 rows and those eyes keep coming up. Version nine computes an expected use count $f$ for each pair of eyes, multiplies its weight by $(f+0.22)^{-0.55}$ and normalizes each row again. It does the same for lower faces, alternates for four rounds and saves the cumulative probabilities.

![The six images at the start of Astra’s v9 preview, seeds 0 to 5. Astra picked this version.](assets/astra-last.png)

Back to the cap. I took the lottery out of the [sampler](code/astra/final/generate.py) and rendered the four most probable choices in order. Then I held the first choice fixed and drew the deformation and exposure again.

![Each row keeps the frame. The first column is its full source photo. The middle four show the most probable combinations. The final two repeat the first choice.](assets/choices-en.png)

Row three again. The two most likely choices, 49.76% and 38.57%, actually have the same eyes. Change the lower face and a pair of large earrings appears. The third choice brings back the original mouth but changes the eyes. [Sources and probabilities](choices.csv)

Look at the second row. The combination the program likes best gets 62.53% of the probability and mangles a pair of glasses.

What I went looking for in the bottom row was the banana.

All four options in that row have the same eyes. In the first the lips are pressed together. In the second the person is suddenly eating a banana. I wanted to see how much of that banana had come along with the mouth.

I found something even better.

![Top row, the sixth consecutive output from Astra. It happened to draw the third most likely combination. Below, I forced the second choice. The three complete source photographs are on the left, the output on the right.](assets/purple-hat.png)

Start with the top row. The three source numbers are [13760](credits.html#p13760), [31273](credits.html#p31273) and [56332](credits.html#p56332). One in the first twenty thousand, one in the next twenty thousand, one in the last twenty thousand. It followed its own rule to the letter.

**All three photographs have that purple hat in them.**

I looked up the credits in FFHQ. The three links go to three different photo pages under the same Flickr account. Somehow, working from the pictures alone, Astra managed to find these three photographs scattered among 60,000 and put them back together.

I checked the rest. In 7 of the 64 final samples at least two sources shared a Flickr account. This was the only one where all three did. One account can photograph any number of people, and we didn’t establish anyone’s identity. What we can say is that separating the photo numbers needn’t separate pictures from a single shoot.

Now look at the bottom row. The banana and the mouth eating it did indeed come together from [47526](credits.html#p47526). Those two large furry ears got cut off at the seam.

I thought of Gemini’s spoon.

With 12 choices for each outer frame, I might have guessed that two draws given the same frame would agree about one time in twelve. Reading the probabilities from the model file gives **50.34%**.

Let $p_{aj}$ be the probability of choosing option $j$ for frame $a$. The probability that two independent draws for the same frame agree, averaged over frames, is

$$
\frac{1}{18\,360}\sum_{a=1}^{18\,360}\sum_{j=1}^{12}p_{aj}^2.
$$

There’s a wrinkle. Version nine divides integer seeds starting at zero into blocks of 18,360. It shuffles the frames once per block so each gets used exactly once.

Our 256 consecutive seeds fell inside one shuffle, so we couldn’t have seen the same frame twice. To see repeats we needed another block of seeds.

We replayed two complete adjacent blocks and paired the draws by frame. In **9,312 of the 18,360 pairs** the program also picked the same option for the eyes and lower face. In 4,633 the final mirror orientation matched as well. These are patch choices. The deformation and exposure can still differ. To replay this experiment all you need is the table, and you don’t have to render a single image.

[Full distribution statistics from the saved model](astra-distribution.json)

<a id="pairing"></a>

“Isn’t that just cutting and pasting faces?”

I think that description misses the most interesting part of the program.

I actually tried cutting and pasting faces at random.

We shuffled the eye and lower-face patches separately within a batch. We preserved the number of appearances and orientation of every patch, kept the outer frames fixed and ran the same rendering code.

![Original Astra samples above and shuffled pairings below. The permutation was applied within a batch of 64. Here are the first six in order.](assets/permuted.png)

Take the second face in the bottom row. The mouth and eyes are sharp. Put them together and I’m no longer sure which side the light is coming from.

We can measure this. Take two 20 × 60 windows, one around the eyes and one around the mouth. In each, subtract the mean brightness on the right from the mean on the left. If a face is lit from the left, the left side tends to be brighter around both the eyes and the mouth. How correlated are those two differences across many pictures?

| 1,000 images per group | Correlation of left–right differences |
|---|---:|
| Real photographs | 0.75 |
| Astra’s chosen patches, before blending | 0.76 |
| Astra’s output | 0.77 |
| Shuffled, before blending | 0.03 |
| Shuffled, after all processing | 0.16 |

The figure and table use permutations within batches of 64 and 1,000 respectively.

I’d like you to look at **0.76**. At this point the patches are still sitting in their files. We haven’t joined a single seam. The eyes and the mouth already agree on which side the light comes from about as well as they do in real photographs.

Astra spent 630.04 MiB storing bits of photographs. Add up the frame numbers, the twelve pairs of indices per frame and their cumulative probabilities. That comes to about **3.43 MiB**.

If I could pick one part of this program to study, I’d take those last few MiB.

### Nearest Neighbors

We decoded every WebP patch and matched it pixel for pixel against the 60,000 originals. There were 18,360 outer frames, 16,026 eye patches and 15,877 lower patches. **All 50,263 had exact matches.** Excluding the holes in the frames, Astra retained **43.51%** of the original pixel locations in the entire dataset. This measures what’s in the parameter files. Pixels in the output also go through interpolation, color adjustment and blending.

Next we took 256 new images each from Gemini and Astra and found their nearest full photographs in RGB space, searching all 60,000 training photos and their reflections. We repeated this with 256 real photos, excluding the query and its reflection. Pixel values range from 0 to 255.

| Query | Median RGB RMSE to nearest photo |
|---|---:|
| Real photographs | 47.85 |
| Gemini | 44.07 |
| Astra | 43.95 |

Gemini and Astra differ by 0.12. I’d never have guessed from those two numbers how differently the programs store information about their training examples.

In fact, for 208 of the 256 Astra outputs the nearest full photograph was one of its three sources. But without a source list, if someone hands me a photo at distance 43.95, how can I tell whether it happens to look similar or actually supplied half the face?

We put the sampling records aside and ran separate searches for the top of the image, the eyes and the mouth, matching normalized brightness patterns and first differences. Then we opened the records. The three searches identified the correct sources 204, 170 and 157 times respectively. **All three top matches were correct for 94 images**, including the portrait with the cap.

Allow each patch to move up to four pixels horizontally and vertically before rescoring and the number of triple hits goes up to **161**. Move the last window from the mouth to the chin, shoulders and lower background and you get **200**. [Local retrieval with shifts](astra-local.json)

In those same 256 images, **the whole-image nearest neighbor found the source of the eyes exactly once**.

The brief prohibited passing off a slightly edited training photograph as new. It left open how much of several different photographs the program could keep. I’m including Astra’s result along with the accounting. For other generators, failing to find a close whole-image neighbor can’t rule out memorization either.

## Claude

The fan on my Mac ran all afternoon.

Claude had been at it for nearly five hours. Memory was getting tight. I could see it was still factoring enormous matrices, and I doubted all that computation was going to buy us much more. I stopped it. It left the working version at that point in `final/`. It called it Q4.

![Claude Q4. The first 64 consecutive results from the same fresh seeds as before.](assets/claude-final.png)

By now we have three quite different ways for portraits to go wrong.

- **Gemini** looks a bit like a soft-focus portrait. The features hold together quite well, the hair and backgrounds go blurry.
- **Astra** comes closest to photography. We’ve seen how much of the original photography went into that.
- **Claude** looks almost impressionistic. The colors, lighting and poses vary quite a bit. Up close, the hair and skin look like broken flecks of paint.

For pictures, I still prefer Gemini and Astra.

As somebody who works on diffusion, though, I found what Claude had done even more surprising.

Because when I read the code I discovered that **after I’d ruled out neural networks, Claude had all but reimplemented a diffusion model.**

It had built a multiscale wavelet representation, conditional probability models, an analytical Bayesian denoiser and a second-order stochastic sampler. Then it fitted a series of non-neural classifiers to keep correcting the distribution of its samples.

All this to make a 128 × 128 face.

### Haar Wavelets

Gemini tried wavelets in v4, got a row of mosaics and went back to PCA on its next attempt. Claude started with whole-image PCA, tried wavelets next and kept going down that road until I stopped it.

Here’s the first time Claude got the whole thing working, followed by the version I stopped at.

![Two 128 × 128 previews from Claude. The top row is P1, the first attempt after whole-image PCA. The bottom row is Q4. First six from each, with no correspondence across rows.](assets/claude-history.png)

The second person in the top row already looks very happy. There are strange streaks of light around her eyes. The next person’s bangs look as though water had run through them. Some of the colors in the bottom row look cleaner. The little dabs of paint on the cheeks are still there.

Looking just at those two rows I might have guessed that Claude spent the afternoon trying to fix that broken-up hair.

What startled me when I read the program was how much work it did at resolutions where you can’t possibly see a strand of hair.

For a moment, try to forget the word “face.”

Gemini’s code has eyes, mouths, hair, catchlights and the outline of a head. Astra’s has facial regions, forehead seams, temples, eyes and the lower face.

**You’ll hardly find any of these concepts in Claude’s main generative model.**

Its view of the world fits in a sentence.

> A high-resolution picture consists of a low-resolution picture and a set of random high-frequency details that depend on the low-resolution picture.

Shrink a 128 × 128 photograph by averaging each block of 2 × 2 pixels into one. That gives you a 64 × 64 image. Do it four more times. All you have left is a 4 × 4 grid of 16 colored squares.

Claude wanted to run this process backwards. It shrank each of 55,000 photographs. Now it had 55,000 tiny grids to learn how the colors tend to be arranged. It also had 55,000 pairs of 4 × 4 and 8 × 8 images. Given the smaller one, what might the larger one look like? It had a set of training pairs like that for every step.

![The first four samples from Claude as they take shape. The numbers are side lengths in pixels. We enlarged each intermediate image to the same size using nearest-neighbor interpolation.](assets/claude.png)

In the first row, by 8 × 8 you can make out a bright area on the left and a dark one on the right. By 32 × 32 you can see a smile. Only in the last two steps can you begin to distinguish individual teeth.

How does it draw column one?

A 4 × 4 RGB image is only 48-dimensional. Claude Gaussianizes each coordinate using empirical quantiles, whitens the result with PCA and fits a mixture of **300 Gaussians with full covariance matrices**. It draws 32 candidates and uses a learned real-versus-generated classifier to weight their chances of being selected.

Even for the very first 16 colored squares, Claude thought it worth training a discriminator.

How do you turn one pixel into four?

Say the original pixel had a brightness of 100. The new pixels could all be 100. Or the two on the left could be 80 and the two on the right 120. Shrink the picture again and you get exactly the same thing. Up close, one might be a patch of smooth skin, the other a shadow along the side of a nose.

Let’s write this down in Haar wavelets. Suppose the 2 × 2 block we want is

$$
\begin{pmatrix}
p&q\\
r&t
\end{pmatrix}.
$$

Given the mean $A$, we can recover the four pixels if we have the differences between left and right, top and bottom, and the two diagonals.

$$
\begin{aligned}
A&=(p+q+r+t)/4,\\
H&=(p-q+r-t)/2,\\
V&=(p+q-r-t)/2,\\
Q&=(p-q-r+t)/2.
\end{aligned}
$$

Three color components, each with its own $H,V,Q$. That’s nine numbers to generate at every location whenever we double the resolution.

There’s an important consequence.

**Each stage has very little power to overrule a decision made one stage earlier.**

Haar reconstruction preserves block means. Shrink the picture again and the new detail cancels out, apart from small effects such as clipping.

I measured this on eight actual trajectories. At each scale the mean RMS difference between the reduced image and its parent was only about 0.45 to 1.23 gray levels.

If the mouth is crooked at 16 × 16, the remaining stages are mostly going to draw that crooked mouth in increasingly exquisite detail.

### Denoising

At each step Claude uses the smaller image to draw a map of how strong the texture should be in different places. Then it fills those nine numbers at each location with random noise and gradually denoises them. The denoiser gets to see both the smaller image and the map of texture strength.

Claude grouped small patches of detail from real photographs and estimated a mean and covariance for each group. If a patch comes from a known Gaussian distribution and we know the strength of the added Gaussian noise, there’s a formula for denoising it. Unsure which group the patch belongs to? Let each group give an answer and weight those answers by how likely the groups are.

If you work on diffusion I really recommend [reading this bit of code](code/claude/final/generate.py). It spells out, term by term, a function we usually train a network to learn.

At each scale Claude draws a map of texture strength, also called an energy map. Divide the wavelet details by the corresponding strengths and you get the normalized details that the denoiser works on. There are connections to [wavelet denoising by Portilla et al.](https://www.cns.nyu.edu/pub/lcv/portilla03-reprint.pdf) and to the later [Wavelet Score-Based Generative Modeling](https://papers.neurips.cc/paper_files/paper/2022/hash/03474669b759f6d38cdca6fb4eb905f4-Abstract-Conference.html).

Take 2 × 2 adjacent locations. That gives us $4\times9=36$ detail coefficients, which I’ll call $u$. Let $c$ include a nearby patch of the coarser picture, the texture strength, local slopes and other context. At fit time a linear regression takes out the predictable part. Claude fits a joint Gaussian mixture to the context and residuals. Condition on $c$ and you get this distribution.

$$
p(u\mid c)=
\sum_k\pi_k(c)
\mathcal N(u;\mu_k(c),\Sigma_k).
$$

Now add Gaussian noise in the usual way.

$$
y=u+\sigma\epsilon,\qquad
\epsilon\sim\mathcal N(0,I).
$$

Within each Gaussian component the minimum mean squared error denoiser has a closed form.

$$
D_k(y,\sigma,c)=
\mu_k+
\Sigma_k(\Sigma_k+\sigma^2I)^{-1}
(y-\mu_k).
$$

I’ve suppressed the dependence of $\mu_k$ on $c$. Think about what this does along one principal axis. If patches in this group naturally vary a great deal in that direction, there’s reason to trust the variation we observe. If they almost never vary along it, the deviation in front of us is probably noise.

One question remains. We haven’t seen the clean patch. How do we know which group it came from?

Use the noisy observation to update the component probabilities.

$$
\gamma_k\propto
\pi_k(c)\,
\mathcal N(y;\mu_k,\Sigma_k+\sigma^2I).
$$

Normalize these weights and average the individual answers.

$$
D(y,\sigma,c)=\sum_k\gamma_kD_k(y,\sigma,c).
$$

The mixture varies with location. Mirror positions share parameters. Even though the code never says “there’s an eye here,” the models near the eyes have seen what tends to happen at just that spot in tens of thousands of aligned photographs.

Average the predictions of overlapping windows and add one more residual correction by ridge regression on the neighborhood.

That gives a diffusion sampler exactly the interface it needs. Put in noisy data and a noise level, get back an estimate of the clean data. Claude plugged in a second-order stochastic sampler whose update matches [DPM-Solver++(2M) SDE in k-diffusion](https://github.com/crowsonkb/k-diffusion/blob/master/k_diffusion/sampling.py#L564-L601).

For additive Gaussian noise, if $D$ is the exact posterior mean, then $(D(y)-y)/\sigma^2$ is the score of the noisy distribution. That’s why I’m comfortable calling this a diffusion model.

The posterior mean for a local Gaussian mixture can be computed exactly. After overlapping the windows and adding the regression correction, I’m less sure that the resulting vector field is the exact score of any consistent global model.

Five doublings. At each scale we generate the missing detail from noise. We have a complete 128 × 128 picture by now.

The first working version, P1, would draw several candidates and pick one. Imagine you finally have a smile in your thumbnail but one cheek is too bright. The next draw might fix the cheek. You take your chances on the smile again.

Starting in Q1, Claude let a discriminator keep editing the same picture. Take 8 × 8. Mix real photographs shrunk to that size with 8 × 8 images from the generator. Train a classifier to tell them apart. Add a little noise to a generated picture and denoise again. You have a proposed edit. Score both versions and use the difference to decide whether to accept the change. The idea of learning to tell generated images from real ones reminded me of GANs.

During development, after a round of edits Claude used the revised batch to fit another classifier. At sampling time all the classifiers come with the program.

![The archived 8 × 8 samples from five attempts. First eight in each row, enlarged as in the original previews. Random choices weren’t all held fixed across versions.](assets/claude-8.png)

Look at the first square in Q2 and Q3. Bright red across the bottom and yellow-green in the top right. I can see a difference. I couldn’t begin to tell you which one looks more like an actual portrait shrunk to 8 × 8.

To work on that question, Q2 split the features into groups and trained separate classifiers. In Q3 Claude added a linear correction to learn the errors its denoiser tended to make. By Q4 it was sharing the same reference points across rounds of classifiers to save some computation.

![The 16 × 16 previews I found for P1, Q1 and Q4. For Q2 and Q3 only the 8 × 8 previews survived.](assets/claude-16.png)

An AUC near 1 means the classifier can easily rank a real picture above a generated one. At 0.5 it’s doing about as well as a coin toss.

The Q4 development log at 16 × 16 is telling. After the energy correction, AUC was 0.889. Two rounds of edits, 0.770. Six rounds, 0.701. Ten rounds, 0.675. Fourteen rounds, 0.655. The pictures were indeed getting harder for those classifiers to tell apart.

I have two reservations. The scores used to accept edits estimate a density ratio. The program doesn’t establish the reversibility conditions that would justify this acceptance rule given its noising, denoising and clipping operations. And some of the classifiers calibrated their combination weights on the same samples used to report AUC. I’d read that curve as a record of the feedback Claude was getting during development. I’d want a fresh test before drawing a stronger conclusion.

The main upsampling pass needs 22 denoiser calls per stage. Five stages make 110 calls.

When we instrumented the program, we counted **1,310 calls per image**.

All 1,200 extra calls went into the 8 × 8 and 16 × 16 stages. A round runs for 7, 8, 8, 7, 10 and 10 steps, or 50 calls. There are ten rounds at 8 × 8 and fourteen at 16 × 16. That accounts for all $50\times(10+14)=1{,}200$ calls. The fraction of calls is quite different from the fraction of wall time. One call at 8 × 8 is much cheaper than one at 128 × 128.

My Mac also had a fair amount of work to do before it could sample a single picture. Claude fitted its discriminators by kernel ridge regression.

For fitting at 16 × 16 it used six groups of features with 6,000 kernel centers each. One 6,000 × 6,000 double-precision matrix takes about 275 MiB. Over 14 rounds, that part alone required 84 linear solves of order roughly 6,000.

In the eight sampling runs we traced, the sampler accepted an average of 12.75 out of 84 proposals at 16 × 16. For three of those images, nothing changed in the last four rounds.

When I stopped it, Claude was planning to do this all over again at 32 × 32. I still have doubts about the return on that computation. Whether it could have done better if I’d let it run is a question the experiment I interrupted can’t answer.

<a id="coarse"></a>

Claude’s notes suggested that the correction it hadn’t had time to fit at 32 × 32 might account for much of the remaining gap.

We could save ourselves a matrix factorization. Take a real FFHQ photograph, shrink it to 32 × 32 and hand it straight to the last two stages. What would they make of it?

![Each row uses one photograph. The first three columns start from real thumbnails of width 16, 32 and 64 respectively and run the remaining stages. The original is on the right. This is a conditional sampling experiment.](assets/parents.png)

Look at the microphone in the third row. Given 32 × 32, the program gets the mouth and microphone in roughly the right places. The metal grille looks like crumpled paper. At 64 × 64 the grille is considerably better, but there are still flecks all over the hair and skin.

This experiment can’t tell us how much another classifier would have helped. It does tell us that even with a real image at 32 × 32, the last two stages produce some of these defects on their own.

### Grid Artifacts

Reading the Haar reconstruction code gave us a simple measurement to try.

Walk along a row of pixels. The first step stays inside a 2 × 2 cell. The next one crosses a cell boundary. Then you’re inside a cell again. Measure how much the brightness changes on each kind of step. Do the same down the columns.

$$
R=\frac{\text{mean absolute change across cells}}
        {\text{mean absolute change within cells}}.
$$

A photograph shouldn’t care very much where I start counting.

![Each dot is an image. The horizontal axis measures the ratio of brightness changes across and within cells. Means are on the right. Each group has 64 images. Claude* is a separate batch saved by Claude during development.](assets/phase.png)

In Claude’s pictures, the average jump in brightness was about 20% larger at cell boundaries.

After noticing this in our 64 fresh samples, we checked the 64 pictures Claude had saved against another 4,936 real photos. That one number separated the two groups with an **AUC of 0.9996**. Shift the counting origin by one pixel and the AUC drops to 0.0005. The ordering almost completely reverses.

This detector knows which grid Claude used. It picks up a particular artifact. As a measure of how good a portrait looks, it would give some curious results. Claude’s first PCA model scored 1.002 on average, almost exactly the same as real photos.

The part I found more interesting was that some of this artifact came from a step Claude had added to make the images look more like photographs.

Claude had noticed that the high-frequency details could be too strong or too weak. It used a quantile map at each location to match the distribution of detail amplitudes to real images. We recorded the first eight complete sampling trajectories immediately before and after this correction at the last stage.

For each cell we took the root mean square of its three luminance Haar coefficients, then pooled cells to calculate the percentiles. We computed $R$ per image and averaged it. The reference photos are FFHQ 55000–55007.

| Statistic | Before | After | Real photos |
|---|---:|---:|---:|
| Median luminance detail amplitude | 9.72 | 7.28 | 7.57 |
| 99th percentile | 66.15 | 79.17 | 81.02 |
| Boundary ratio $R$ | 1.056 | 1.188 | 1.005 |

The correction worked. It got the median about right and brought back the strongest details. **The grid artifact got worse in all eight images.** We repeated the test with eight real 64 × 64 thumbnails, running just the last stage and holding the random draws fixed. Mean $R$ rose from 1.054 to 1.173.

Look at the numerator and denominator separately. The average change across cells rose only from 9.83 to 9.96. Within cells it fell from 9.31 to 8.45. Cell boundaries can stand out more when the interiors get smoother.

How can both things be true? It’s easy to see in one dimension. Let $L_i$ and $R_i$ be the two pixels in pair $i$. Let their mean be $m_i$ and their difference be $d_i=R_i-L_i$. The jump across the boundary is exactly

$$
L_{i+1}-R_i=m_{i+1}-m_i-\frac{d_i+d_{i+1}}{2}.
$$

On a ramp that rises by one at every step, adjacent means differ by two. The last term subtracts one. The step across the boundary comes out to exactly one as well. Adjusting the distribution of $|d_i|$ in each cell can spoil that agreement.

I like this result. A model spent hours learning to make local statistics look more like photographs. In the end, we could spot its work by counting every other pixel.

<a id="baselines"></a>

## Comparison with StyleGAN2

We gave the same 1,000 Astra images to two evaluators. With Astra’s own features and reference set, the distance was **6.86**. With Gemini’s evaluation code it was **9.31**. We hadn’t changed a single image.

All three developers used Fréchet distances. Gemini described a photograph with histograms of oriented gradients and color features. Astra wrote its own features for color, contrast and texture. Fit Gaussians to those features and the formula can look exactly like [FID](https://arxiv.org/abs/1706.08500). Change the features and the scale changes. Looking up 6.86 on a GAN leaderboard gets me nowhere.

So where did the 27.11 in the opening table come from?

After the three language models finished, we froze all six programs and their parameters and ran a separate experiment. The original task ruled out neural networks even for automated evaluation. Here we used two pretrained networks. One drew pictures. The other looked at them. None of the three developers saw the scores.

For the first job we used NVIDIA’s [StyleGAN2](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/d72cc7d041b42ec8e806021a205ed9349f87c6a4/train.py#L294) with the public FFHQ 256 × 256 weights. We reduced the output to 128 × 128.

![The first six draws from each batch. From the top, StyleGAN2, Astra, Gemini and Claude Q4. You’ve seen the bottom three rows at the start of this post.](assets/gan.png)

Look at the glasses in the third picture in the top row. They’ve turned with the head. The lens on the left is barely a sliver. Now look at the sunglasses in the fifth picture of row two. To put that first pair of glasses on somebody else, Astra would probably need a head turned at just the right angle.

For the second job we used Inception v3. A picture goes in and 2,048 numbers come out. We compared two batches of these vectors in two ways. FID compares their means and covariances. [KID](https://arxiv.org/abs/1801.01401) uses a cubic polynomial kernel to compare similarities within each batch and across batches. Lower is better in both columns.

We took **1,000 consecutive images** from each program. The fixed reference set was **5,000 photographs**, FFHQ IDs 60000 through 64999. None of the three developers had access to them. StyleGAN2 was trained under different conditions and may have seen those photographs.

I had 5,000 real photographs left over. I split them into five batches of 1,000 and put them through the same test. Their average gave me the first row of the opening table. Here it is again for reference.

| 1,000 images per batch | FID ↓ | KID × 1,000 ↓ |
|---|---:|---:|
| FFHQ, mean of five batches | 23.40 | 0.01 |
| StyleGAN2 | **24.95** | **0.53** |
| Astra first | 34.98 | 5.64 |
| Astra last | **27.11** | **3.67** |
| Astra last, shuffled | 33.16 | 7.45 |
| Gemini first | 145.97 | 119.52 |
| Gemini last | 150.32 | 136.75 |
| Claude first | 151.10 | 131.90 |
| Claude Q4 | 173.51 | 161.15 |
| PPCA, rank-256 approximation | 260.59 | 265.89 |

[All batches and image digests](scores.csv) · [Weights, methods, reproduction and published scores](external.html)

**Start with the first row.**

If you’ve read a few GAN papers, 24.95 might look like a terrible FID. Here even FFHQ against FFHQ scored **23.15 to 23.91** over five attempts.

One reason is easy to see. With 2,048 numbers per photograph and only 1,000 photographs, the sample covariance matrix has rank at most 999 after centering. We can get two quite different Gaussians from the same underlying distribution. The [finite-sample bias also depends on the generator](https://arxiv.org/abs/1911.07023). Subtracting 23.40 from every row won’t give us the large-sample FID. The five real batches scored between −0.10 and 0.17 on KID × 1,000. The estimator we used can give slightly negative values.

**How close did Astra get to StyleGAN2?**

On the first batch, the FID gap was 2.17. After seeing that, I had each program draw the next 1,000 images. This time StyleGAN2 scored 25.08 and Astra scored 26.22. They were close both times on FID. Look across to the other column, though. StyleGAN2 scored 0.53 and 0.55 on the two batches. Astra scored 3.67 and 3.12.

The comparison I find most revealing is still Astra against the shuffled version of itself.

It had every photograph it had before. Every pair of eyes appeared exactly as often. Let the eyes and mouths pick their partners independently and KID × 1,000 went from **3.67** to **7.45**. Earlier we’d gone to the trouble of writing a program to see whether the eyes and mouth agreed on the direction of the light. Nobody told Inception to look at the light. The shuffle alone can’t tell us how much of the change came from lighting, seams or the shape of the face.

Of course, a program that simply returned training photographs could score very well here too. Astra’s files preserve 43.51% of the original pixel positions in the training set. Nothing in that score tells me where the purple hat came from.

**There were two rows I thought I’d gotten backwards.**

Go back to Gemini’s first and last samples. I know immediately which faces look more human to me. Yet FID climbed from 145.97 to 150.32 and KID went up too. On the next 1,000 images FID went from 145.15 to 152.07. Claude also got worse on both measures between its first attempt and Q4, where I stopped the run.

Break down Gemini’s FID on the first batch. The covariance term fell from 82.40 to 77.18. The mean term rose from 63.58 to 73.14. In Inception’s feature space the pattern of variation across faces had come closer to that of photographs, even as the center of the whole batch moved farther away.

I kept thinking of my first impression of those 64 faces. Everybody looked different, yet I could tell at a glance that the same artist had painted all of them. Could that style push a lot of feature vectors in the same direction? These two numbers alone can’t tell us.

Finally, let’s switch off Inception. Here are three things we can measure in the pixels of the original six batches of 64 images.

| 64 images per group | Contrast | Neighbor difference | Grid ratio $R$ |
|---|---:|---:|---:|
| FFHQ | 57.69 | 8.81 | 1.002 |
| Gemini first | 50.08 | 4.78 | 1.002 |
| Gemini last | 55.83 | 4.82 | 1.046 |
| Astra first | 54.45 | 7.95 | 0.999 |
| Astra last | 57.74 | 8.79 | 1.003 |
| Claude first | 53.46 | 5.44 | 1.002 |
| Claude Q4 | 55.50 | 8.52 | 1.197 |

Brightness is $0.299R_\mathrm{red}+0.587G+0.114B$, on a scale of 0 to 255. Contrast is the standard deviation of brightness within an image. Neighbor difference is the mean absolute change between horizontal and vertical neighbors. All three columns are per-image measurements averaged over 64 images. [Raw measurements](batch.csv)

The Gemini rows surprised me most. Scroll back to the first two figures. The faces have changed enormously. The average difference between adjacent pixels has gone from 4.78 to 4.82. Claude took it from 5.44 to 8.52, almost up to the level of photographs, but some of those changes fall on a fixed grid. Astra comes close to the real photos on all three measures. It kept a great many real patches.

If I asked a developer to optimize these three numbers, even a match to two decimal places would leave me wanting to open the pictures. None of the three tells me whether those eyes and that mouth are smiling together.

## What the Programs Store

| Developer and setting | Size | Fit time | Per image |
|---|---:|---:|---:|
| Gemini · Carbon-high | 216 MiB | ~395 s | 15.1 ms |
| GPT-6.3-Astra · Max | 634 MiB | ~152 s | 18.3 ms |
| Claude Opus 5.6 · Max | 317 MiB | ~75 min | 2.16 s |

Sizes include code and parameters. Fitting times cover the selected method only, as reported by each developer. The amount of trial and error and the stopping conditions varied considerably. We timed sampling on the same Mac, excluding disk writes. Claude’s row describes Q4, the version I stopped at. [Measurement details](#notes)

Close all three language models, take these files to another computer, and the programs will keep drawing faces.

Take a pair of eyes. Gemini kept 241 patterns of fine detail around the eyes and a few lines of code to add highlights. Astra’s files contain 16,026 pairs of eyes cut out of photographs. You can trace a pair all the way back to the photographer. Claude stored means, covariances and regression coefficients that vary with position. To see the eyes, you have to wait for that little picture to grow several times.

You could call that overfitting. A neural network learns from the data too. It keeps what it learns in its weights. In these experiments with Heuristic Learning, what the program learned ended up in its code and its data files. Which way works better? For more than a decade, the progress of neural networks seemed to have settled that question. With language models now able to write programs like these, I think it’s worth asking again.

P.S. At the start I left the size of the parameter files unrestricted. Writing this, I went back to Jiayi’s instructions for ImageNet 6.2 Astra. One rule I’d left out was a [**64 MiB** limit on the submission](https://trinkle23897.github.io/beating-neural-nets/prompts/imagenet/6.2/task.md). None of our three final programs would fit.

What if we put just that rule back? Which photographs would Astra discard first? Would Gemini keep fewer groups or give each group fewer degrees of freedom? Where would Claude spend its computation?

I’ll try that next time.

---

<a id="samples"></a>

## Reproduction

[GitHub repository](https://github.com/TtoastXin/heuristic-image-generation) · [Download the reproduction kit](reproduce.zip) · [Bilingual instructions](reproduce.md) · [Original prompt](prompt.txt) · [Original TASK.md](TASK.md) · [Photo credits and licenses](credits.html)

We generated six batches from the first and last programs with fresh seeds after development. The comparisons labeled v, P or Q come from previews saved during development. Holding a group fixed, forcing a particular combination, turning off catchlights and finishing real thumbnails were our own later experiments on copies.

The [archive manifest](history.csv) gives filenames, original resolutions, positions and checksums for 184 cells in 28 rows. The [three sources of each archived Astra image](history-astra.csv) can be matched against the [additional photo credits](credits-extra.csv). Checking what a version actually drew and rebuilding all its fitted parameters from scratch are different questions.

### Checking the Results

Unzip the kit and enter `reproduce/`. Checking the archived samples and records takes just Python, NumPy and Pillow. No generator runs.

```sh
python -m pip install numpy Pillow
python verify.py
python verify_history.py
python external/verify_table.py
```

This checks all 384 RGB samples, recomputes contrast, neighbor difference and grid ratio in the 64-image table and checks Gemini’s overlap errors, Astra’s retrieval hits and Claude’s grid test. It uses stored rankings and source records for retrieval and per-image measurements for the real photos. With FFHQ you can recompute the real reference as well. See the [grid code](grid_check.py), [individual scores](grid_scores.csv), [nearest neighbors](retrieval.csv), [Astra source IDs](astra.csv) and [permutation](permutation.csv).

`verify_history.py` separately checks the RGB pixels of 184 cells in ten archive figures. The manifest also records SHA-256 digests of the original full PNG sheets. The kit includes just the cells shown.

`external/verify_table.py` recomputes FID and KID from the saved statistics without loading a neural network. The [instructions](external.html) cover PPCA, StyleGAN2 and Inception. You can inspect [all 18 results](scores.csv) directly. Recomputing FID and KID from the images also needs the last 10,000 FFHQ thumbnails and the public Inception weights.

### Fitting and Sampling

Start with the [official FFHQ 128 × 128 thumbnails](https://github.com/NVlabs/ffhq-dataset#download). The original nested folders work. Substitute the local path on the first line. Only the first 60,000 images are used. Pick one developer to start with. Here’s Gemini.

```sh
python run.py prepare /path/to/thumbnails128x128 --verify
python -m pip install scipy scikit-image
python run.py fit gemini
python run.py sample gemini --version first --count 64
python run.py sample gemini --version final --count 64
python review.py gemini
```

Substitute `astra` or `claude` for `gemini` to run the corresponding experiment. Fitting Astra requires a C++17 compiler. Claude’s fitting scripts use Accelerate, Clang and zsh on macOS, with about 20 GB of intermediate files and substantial memory use at the 16-pixel stage. For a quick check just run `verify.py` above.

The main kit contains fitting and sampling code, experiment logs, checks, sample sheets and numerical records. Supply the training data or fitted parameters separately. File digests for the original parameters are included. We verified isolated sampling and repeatability for each version and reran the three diagnostics with the original parameters. Astra’s own experiment log also reports a byte-identical refit from PNGs. We didn’t refit the three programs while preparing this post. In particular, we provide Claude’s original rebuild procedure without an end-to-end rerun. Refits on other machines or numerical libraries can change pixels.

All six batches start at the fresh seed `1732050807`. Each shows 64 consecutive seeds in row-major order. The links below give full-size contact sheets and the original sampling code.

| Program | First version | Last version |
|---|---|---|
| Gemini | [64 images](assets/gemini-first.png) · [code](code/gemini/first/generate.py) | [64 images](assets/gemini-final.png) · [code](code/gemini/final/generate.py) |
| GPT-6.3-Astra | [64 images](assets/astra-first.png) · [code](code/astra/first/generate.py) | [64 images](assets/astra-final.png) · [code](code/astra/final/generate.py) |
| Claude Opus 5.6 | [64 images](assets/claude-first.png) · [code](code/claude/first/generate.py) | [64 images](assets/claude-final.png) · [code](code/claude/final/generate.py) |

Give a fresh session only [TASK.md](TASK.md) and `data/train/` and send the [prompt](prompt.txt). Keep this kit and its solutions outside that workspace. I used the same initial prompt and task file in all three runs. Running HL again can yield a different algorithm.

<a id="notes"></a>

### Experimental Details

One run per developer. The time available, compute budgets and stopping criteria differed. Claude fitted on the first 55,000 images and used the remaining 5,000 for development-time evaluation. The opening reference row and real thumbnail experiment start at 55000. These photographs were available to the other two programs for development. The 64 real pictures in the Gemini section come from another reference sheet it saved. The conditional experiments and correction ablations each used eight images. We ran these diagnostics after development and never fed the results back to the developers.

The final sampling scripts have 370, 266 and 275 lines respectively, including blanks and comments. Sizes include code and parameters, excluding general-purpose libraries. Fit times come from the original logs. Gemini’s estimate includes alignment, Astra timed a full refit and Claude added up times for individual stages. These exclude trial and error. The sampling measurements were taken on the same Mac with separate copies, excluding PNG encoding and disk writes. We averaged 1,000 images each for Gemini and Astra and eight instrumented trajectories for Claude. Claude took 150.8 seconds to generate and save 64 images in one process.

One ambiguity in the brief concerns Gemini’s [Lucas–Kanade-style alignment](code/gemini/align_dataset.py). It computes spatial image gradients and repeatedly solves local 2 × 2 least-squares systems to update displacements. The generator parameters were fitted without gradient descent. The brief leaves open whether this kind of iterative registration counts as “gradient-based optimization.”

[Claude’s archived batch](assets/claude-archive.png) · [Stage timings](timings.csv) · [Detail quantiles](quantiles.json) · [Per-stage corrections](fulltrace.csv) · [Real thumbnail experiment](teacher_summary.csv) · [Last-stage ablations](last_stage.csv)

Photographs from [Flickr-Faces-HQ](https://github.com/NVlabs/ffhq-dataset#licenses), assembled by NVIDIA. See Karras, Laine and Aila, [A Style-Based Generator Architecture for Generative Adversarial Networks](https://arxiv.org/abs/1812.04948). The [credits](credits.html) identify how individual photos were used and link to photographers, originals and licenses.
