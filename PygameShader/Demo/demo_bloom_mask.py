"""
PygameShader Bloom Demo
=======================

Purpose
-------
Demonstrate the CPU-based bloom effect provided by PygameShader.

This demo applies a bloom effect directly to a Pygame surface using
CPU processing only. It demonstrates:

    - Bright-pass filtering controlled by a dynamic threshold.
    - Bloom/halo generation around bright areas.
    - Optional spatial masking using an alpha mask.
    - Real-time FPS measurement.
    - Dynamic variation of the bloom threshold.

The bloom threshold continuously oscillates between 0 and 255,
allowing the visual impact of the bright-pass filter and bloom
effect to be observed interactively.

No CUDA, OpenGL, or GPU shader processing is used by this demo.
"""

import pygame

from PygameShader import bloom
from pygame.transform import smoothscale


# ---------------------------------------------------------------------------
# Initialize Pygame's font system.
#
# The font is used to display the current and average CPU frame rate
# in the upper-left corner of the display.
# ---------------------------------------------------------------------------
pygame.font.init()
font = pygame.font.SysFont("Arial", 15)


def show_fps(screen_, fps_, avg_) -> list:
    """
    Display the current and average CPU frame rate.

    Parameters
    ----------
    screen_ : pygame.Surface
        Destination display surface.

    fps_ : float
        Current FPS value reported by Pygame's clock.

    avg_ : list
        List containing recent FPS measurements.

    Returns
    -------
    list
        Updated FPS history. The list is limited to the most recent
        200 samples.
    """

    # Format the current FPS value for display.
    fps = f"CPU fps:{fps_:.3f}"

    # Calculate the average FPS from the collected samples.
    av = sum(avg_) / len(avg_) if len(avg_) > 0 else 0

    # Render and display the current FPS.
    fps_text = font.render(
        fps,
        True,
        pygame.Color("beige")
    )
    screen_.blit(
        fps_text,
        (10, 0)
    )

    # Display the average FPS when samples are available.
    if av != 0:
        av = f"avg:{av:.3f}"

        avg_text = font.render(
            av,
            True,
            pygame.Color("beige")
        )
        screen_.blit(
            avg_text,
            (120, 0)
        )

    # Keep only the most recent 200 FPS measurements.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


# ---------------------------------------------------------------------------
# Display configuration.
# ---------------------------------------------------------------------------
WIDTH = 800
HEIGHT = 600

SCREEN = pygame.display.set_mode(


    (WIDTH, HEIGHT),
    pygame.SCALED,
    32
)

pygame.init()


# ---------------------------------------------------------------------------
# Load the background image.
#
# The demo requires space3.jpg to be present in the Assets directory.
# ---------------------------------------------------------------------------
try:
    background = pygame.image.load(
        "../Assets/space3.jpg"
    ).convert()

except FileNotFoundError:
    raise FileNotFoundError(
        "\nImage file space3.jpg is missing from the Assets directory."
    )


# Scale the background to match the display resolution.
background = pygame.transform.smoothscale(
    background,
    (WIDTH, HEIGHT)
)

# Keep an unmodified copy of the background.
image = background.copy()


# ---------------------------------------------------------------------------
# Create the radial bloom mask.
#
# The mask controls where the bloom effect is applied:
#
#     0   -> bloom disabled
#     255 -> bloom fully applied
#
# The alpha channel is extracted as a 2D NumPy array and passed directly
# to the bloom function.
# ---------------------------------------------------------------------------
mask_surface = smoothscale(
    pygame.image.load("../Assets/radial4.png"),
    (WIDTH, HEIGHT)
).convert_alpha()

mask = pygame.surfarray.pixels_alpha(
    mask_surface
)


# ---------------------------------------------------------------------------
# Initialize the demo state.
#
# BPF is the Bright Pass Filter threshold. It continuously moves between
# 0 and 255 so that the effect of changing the brightness threshold can
# be observed in real time.
# ---------------------------------------------------------------------------
FRAME = 0
CLOCK = pygame.time.Clock()

GAME = True

# Direction of the threshold animation.
V = -1

# Initial Bright Pass Filter threshold.
BPF = 255

# FPS history used to calculate the running average.
avg = []


# ===========================================================================
# Main demo loop
# ===========================================================================
while GAME:

    # Process pending Pygame events.
    pygame.event.pump()

    for event in pygame.event.get():

        # Read the current keyboard state.
        keys = pygame.key.get_pressed()

        # Escape terminates the demo.
        if keys[pygame.K_ESCAPE]:
            GAME = False
            break

    # -----------------------------------------------------------------------
    # Restore the original image before applying the bloom effect.
    #
    # This prevents successive frames from accumulating the previous
    # frame's bloom.
    # -----------------------------------------------------------------------
    SCREEN.blit(
        image,
        (0, 0)
    )

    # -----------------------------------------------------------------------
    # Apply the CPU-based bloom effect.
    #
    # threshold_ controls which pixels contribute to the bloom.
    # fast_=True selects the optimized bloom implementation.
    # mask_ restricts the bloom spatially using the radial mask.
    # -----------------------------------------------------------------------
    bloom(
        SCREEN,
        threshold_=BPF,
        fast_=True,
        mask_=mask
    )

    # -----------------------------------------------------------------------
    # Measure and display the current FPS.
    # -----------------------------------------------------------------------
    t = CLOCK.get_fps()

    avg.append(t)

    avg = show_fps(
        SCREEN,
        t,
        avg
    )

    # Update the Pygame clock.
    CLOCK.tick()

    FRAME += 1

    # -----------------------------------------------------------------------
    # Animate the Bright Pass Filter threshold.
    #
    # Reverse the direction when either limit is reached, producing a
    # continuous oscillation between 0 and 255.
    # -----------------------------------------------------------------------
    # Animate the Bright Pass Filter threshold between 0 and 255.
    BPF += V

    if BPF >= 255:
        BPF = 255
        V = -1

    elif BPF <= 0:
        BPF = 0
        V = 1

    # Update the window title with the current performance information.
    pygame.display.set_caption(
        "Demo bloom effect %s fps (%sx%s)"
        % (
            round(t, 2),
            WIDTH,
            HEIGHT
        )
    )
    # Present the completed frame.
    pygame.display.flip()

# ---------------------------------------------------------------------------
# Shut down Pygame cleanly after leaving the main loop.
# ---------------------------------------------------------------------------
pygame.quit()