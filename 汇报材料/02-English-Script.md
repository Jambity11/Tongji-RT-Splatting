# RT-Splatting | English presentation script

**Four speakers · 11 slides · 9 minutes 40 seconds**

> Read the paragraphs aloud. The quoted cues are for the presenters. Start each video with one click and keep speaking while it plays. The times include playback.

## Speaker 1 · The problem · 0:00–2:00

### Slide 1 · RT-Splatting · 0:00–0:20

> Click the van video on the right. It runs for 18 seconds.

Hello everyone. Today we’ll talk about RT-Splatting. Look at the van windows. We can see the seats inside and the buildings reflected in the glass. How can a model learn both from photos?

### Slide 2 · How does 3D Gaussian splatting work? · 0:20–1:10

> Point to the teapot first, then the ellipses on the right.

We start with photos of a scene. Our goal is to show it from a new camera position.

In 3D Gaussian Splatting, or 3DGS, the model builds this teapot from many small, soft shapes called Gaussians. Each one has a position, size, orientation, color and opacity. Opacity tells us how much it blocks our view.

On the screen, each shape looks like a soft ellipse. We mix their colors from front to back. We call this alpha blending.

### Slide 3 · Why is glass hard to reconstruct? · 1:10–2:00

> Point to the dark patch on the glass lid. Pause after the question and hand over to Speaker 2.

Look at the top of this glass case. On the left is our phone photo. We can see a dark reflection on the lid and a fan inside the case.

On the right, standard 3DGS keeps the fan clear, but the reflection is much weaker.

Some methods use high opacity to find a surface. But high opacity also hides the fan. How can we find the glass surface and still see the fan behind it?

## Speaker 2 · How the model renders glass · 2:00–4:20

### Slide 4 · Glass has a surface but blocks little light · 2:00–2:50

> Move from air to glass to wood. Pause on the middle image.

RT-Splatting learns two values for each Gaussian. Occupancy tells us where a surface is. Opacity tells us how much light it blocks.

Look at the flower. On the left, there is only air in front of it. In the middle, the glass has high occupancy and low opacity. The model can find the glass, and we can still see the flower.

On the right, wood has high values for both. It blocks our view.

### Slide 5 · Two light paths reach the same pixel · 2:50–4:20

> Point to the vertical glass pane. Trace both paths toward the camera in the lower left.

The vertical line is the glass. The plant and the camera are on the same side. The teapot is behind the glass.

Follow the orange line. Light from the plant hits the glass and bounces toward the camera. This is reflection.

The surface normal points straight out from the glass. The model uses it and the viewing direction to find the reflection. A small neural network predicts the reflected color.

Follow the blue line. Light from the teapot passes through the glass. This is transmission.

Both paths use the same set of Gaussians. The model uses the surface for reflection. For transmission, it mixes colors along the viewing ray. Both paths meet at the same pixel.

Each photo shows only the final image. How does the model learn which part is the reflection?

> Hand over to Speaker 3.

## Speaker 3 · How the model learns · 4:20–6:10

### Slide 6 · How can a reflection turn into false geometry? · 4:20–5:30

> Point to the window reflection, then to the orange shapes behind the glass.

During training, the model compares its image with a real photo. If the window reflection is too dark, the model may add bright spots behind the glass to match the photo.

The orange shapes show this mistake. From one angle, the image may look fine. When we move the camera, those spots seem to float.

The authors use gradient gating. A gradient tells the model what to change. The gate looks for sharp changes in the reflection. In these areas, it reduces the update to the scene behind the glass.

Does this help? Let’s look at the authors’ test.

### Slide 7 · What changes when the authors remove the gate? · 5:30–6:10

> Compare the middle and right images. Point to the left edge of the windshield.

Look at the middle image from the paper. Without the gate, a pale streak appears on the windshield. The full model reduces it.

A higher PSNR means a closer match to the photo. Across two scenes, the gate improved PSNR in glass areas by about zero point two three decibels.

What happened when we tried the method at Tongji?

> Hand over to Speaker 4.

## Speaker 4 · Our experiments and demo · 6:10–9:40

### Slide 8 · How we reproduced RT-Splatting · 6:10–7:15

> At 6:10, play the left video for 18 seconds. Keep speaking after it ends.

We first ran the official code on the Van scene. The authors provided photos, camera poses and glass masks. We trained from scratch and tested on thirty new views.

For each scene, we used one RTX forty ninety and trained for sixty-one thousand steps.

> Around 6:38, play the right video for 25 seconds.

At Tongji, we filmed a glass case at three heights. COLMAP found the camera poses for all two hundred frames. We marked the glass in nine frames. SAM two tracked it in the rest.

We used one hundred and seventy-five views for training and twenty-five for testing. We also trained standard 3DGS on the same views.

### Slide 9 · Masked PSNR improved in all 25 campus views · 7:15–8:00

> Return to the dark patch from Slide 3. Then point to the last column.

Remember the dark reflection on the lid? RT-Splatting brings more of it back. This view shows the biggest improvement.

The full images look similar. We scored both methods with the same glass masks. RT-Splatting scored higher in all twenty-five views. The average gain was about one point eight decibels.

We compared two training setups. RT-Splatting also trained longer and used glass masks during training.

### Slide 10 · What can we do with the two layers? · 8:00–9:10

> At 8:00, play the left video for 20 seconds. Point to the small views on the right of that video.

Watch the top of the case as the camera rises. The reflection changes with the viewing angle. The large image shows the final result. The upper right shows the reflection. In the lower right, we can still see the fan through the glass.

> Around 8:30, play the right video for 10 seconds. Point to the slider.

Now watch the slider. At one hundred percent, we see the original image. At zero, the reflection fades. At two hundred percent, it gets stronger.

The fan stays in place. We built this viewer to edit the layers saved by the model. We can change the reflection without training the model again.

### Slide 11 · Summary and references · 9:10–9:40

> Leave the references on screen for questions.

RT-Splatting separates occupancy from opacity. It can find the glass and still see through it.

Gradient gating helps keep reflections out of the background.

The model assumes light travels straight through the glass. Thick glass can bend light and distort the view.

Thank you. Any questions?

---

## Rehearsal notes

| On screen | Say it aloud |
|---|---|
| 3DGS | three dee gee ess |
| RT-Splatting | ar tee splatting |
| COLMAP | col-map |
| SAM 2 | Sam two |
| PSNR | pee ess en ar |
| 0.23 dB | zero point two three decibels |
| 1.8 dB | one point eight decibels |

[中文对照稿](03-中文讲稿.md) · [四人分工与讲解思路](01-汇报思路.md)
