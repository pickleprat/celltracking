# Approach

We will keep image n's raw image, n-1 raw image, and n+1 raw image as the
input, and pass it through the segmentation layer, which will produce each
of the three images' independent segments. Then we will use the independent
segments of the three images to predict the nth image's tracking.

We will not design for the touching/adjacent-cells segmentation problem now —
we'll come to that problem when it happens.

The tracking stage predicts the nth tracking image.

We will handle mitosis in v1.

# Open problems (not thought through yet)

- Touching/adjacent cells
- Mitosis

