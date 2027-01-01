# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Constants shared by training and rendering. Changing most of them means preparing and training again."""

SIZE = 256               # side of the stabilised face crop, pixels
EYE_SPAN = 133.35        # distance between the outer eye corners in the crop
ANCHOR_Y = 25.14         # height of the centre of the eye and nose anchors in the crop
CHIN_LIMIT = 225.0       # a long face is scaled down until its chin stays above this line
COMPONENTS = 24          # mouth and jaw shape coefficients
HOLE_VERSION = 1         # raise when shape.hole changes: a renderer only suits the hole it was trained with
WIDTHS = (24, 48, 96, 192, 256)   # channels of the renderer, level by level
CONTEXT = 2              # neighbouring frames of motion the renderer sees on each side

FPS = 25                 # clips are converted to this rate; the motion networks predict at it
SAMPLE_RATE = 16_000
AUDIO_RATE = 50          # audio features per second

MIN_CLIP_SECONDS = 5.0
MIN_CLIPS = 4            # one test clip, one for choosing checkpoints, two to learn from
MIN_FACE_SHARE = 0.9     # a clip with a face in fewer frames than this is left out
SEEDS = (0, 1, 2)        # motion networks that are averaged
