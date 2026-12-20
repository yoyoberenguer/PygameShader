"""
PygameShader Cartoon Effect Demo
================================

Purpose
-------
Demonstrate the CPU-based cartoon effect provided by PygameShader.

The demo continuously applies the ``cartoon()`` shader to a background
image and displays the resulting stylized image in real time.

The cartoon effect combines several image-processing operations:

    - Sobel edge detection
    - Median filtering
    - Color quantization
    - RGB blending

The example also demonstrates how the effect can be applied repeatedly
to a Pygame surface while displaying the current frame rate.

Press ESC to exit the demo. The demo automatically terminates after
approximately 20 seconds.
"""

import time

import pygame
from pygame import BLEND_RGB_ADD

from PygameShader import cartoon


# ---------------------------------------------------------------------------
# Display configuration.
# ---------------------------------------------------------------------------
WIDTH = 800
HEIGHT = 600

SCREEN = pygame.display.set_mode(
    (WIDTH, HEIGHT), pygame.SCALED,
    32
)

pygame.init()
pygame.font.init()

font = pygame.font.SysFont("Arial", 15)


def show_fps(screen_, fps_, avg_) -> list:
    """
    Display the current and average frame rates.

    Parameters
    ----------
    screen_ : pygame.Surface
        Display surface.
    fps_ : float
        Current frame rate.
    avg_ : list
        History of frame-rate measurements.

    Returns
    -------
    list
        Updated frame-rate history.
    """

    fps = str(f"CPU fps:{fps_:.3f}")
    av = sum(avg_) / len(avg_) if avg_ else 0

    fps_text = font.render(fps, True, pygame.Color("beige"))
    screen_.blit(fps_text, (10, 0))

    if av:
        avg_text = font.render(
            f"avg:{av:.3f}",
            True,
            pygame.Color("beige")
        )
        screen_.blit(avg_text, (120, 0))

    # Limit the history length.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


# ---------------------------------------------------------------------------
# Load and prepare the background image.
#
# The image is converted to the display-compatible pixel format and
# resized to match the demo window dimensions.
# ---------------------------------------------------------------------------
BACKGROUND = pygame.image.load(
    "../Assets/background.jpg"
).convert()

BACKGROUND = pygame.transform.smoothscale(
    BACKGROUND,
    (WIDTH, HEIGHT)
)


# ---------------------------------------------------------------------------
# Create a working copy of the background.
#
# The original BACKGROUND image is kept unchanged so that the working
# surface can be restored after each frame.
# ---------------------------------------------------------------------------
bck = BACKGROUND.copy()


# ---------------------------------------------------------------------------
# Initialize the display and timing objects.
# ---------------------------------------------------------------------------
pygame.display.set_caption(
    "Demo cartoon effect"
)

FRAME = 0
CLOCK = pygame.time.Clock()

GAME = True

# Store the start time used to automatically terminate the demo.
t = time.time()

avg = []
# ===========================================================================
# Main demo loop
# ===========================================================================
while GAME:

    # -----------------------------------------------------------------------
    # Process pending Pygame events.
    # -----------------------------------------------------------------------
    pygame.event.pump()

    for _ in pygame.event.get():

        # Read the current keyboard state.
        keys = pygame.key.get_pressed()

        # Press ESC to exit the demo.
        if keys[pygame.K_ESCAPE]:
            GAME = False
            break

    # -----------------------------------------------------------------------
    # Apply the cartoon effect to the working surface.
    #
    # Parameters:
    #
    #     median_kernel=5
    #         Use a 5x5 median filter to smooth the image.
    #
    #     color=7
    #         Reduce the number of color levels to create the
    #         characteristic posterized appearance.
    #
    #     sobel_threshold=8
    #         Detect relatively subtle edges.
    #
    #     BLEND_RGB_ADD
    #         Add the processed edge information to the source image.
    #
    # The cartoon() function modifies its input surface in place.
    # -----------------------------------------------------------------------
    surf = cartoon(
        bck,
        median_kernel = 5,
        color = 24,
        sobel_threshold = 8,
        flag=BLEND_RGB_ADD,
        emboss_image = True,
        emboss_flag = 0

    )

    # -----------------------------------------------------------------------
    # Display the processed image.
    # -----------------------------------------------------------------------
    SCREEN.blit(
        surf,
        (0, 0)
    )


    # Update the Pygame timing information.
    CLOCK.tick()

    # Display frame-rate statistics.
    t = CLOCK.get_fps()
    avg.append(t)
    avg = show_fps(SCREEN, t, avg)

    FRAME += 1

    # -----------------------------------------------------------------------
    # Display the current FPS and window dimensions in the title bar.
    # -----------------------------------------------------------------------
    pygame.display.set_caption(
        "Test shader cartoon %s fps (%sx%s)"
        % (
            round(CLOCK.get_fps(), 2),
            WIDTH,
            HEIGHT
        )
    )
    # Present the completed frame.
    pygame.display.flip()

    # -----------------------------------------------------------------------
    # Restore the working surface from the original background.
    #
    # This is necessary because cartoon() modifies bck in place.
    # Without restoring it, the cartoon effect would be applied
    # repeatedly to the already-processed image on every frame.
    # -----------------------------------------------------------------------
    bck.blit(
        BACKGROUND,
        (0, 0)
    )

