"""
PygameShader DEMO - Predator Vision
====================================

Demonstrates the Predator Vision effect using PygameShader.

The demo cycles through several visual effects:

    1. GPU-based Predator Vision with bloom.
    2. Blue Predator Vision using the CPU bloom shader.
    3. Red Predator Vision using the CPU bloom shader.
    4. Standard bloom effect.

The demo also demonstrates:

    - GPU-based shader processing.
    - CPU-based bloom processing.
    - Color scaling effects.
    - Additive and maximum RGB blending.
    - Dynamic bloom threshold animation.
    - Sound synchronization with visual effects.
    - Real-time FPS display.

Controls
--------
ESC
    Exit the demo.

Assets
------
The following files are required in the ``../Assets`` directory:

    city.jpg
        Background image used by the demo.

    predator.ogg
        Sound effect synchronized with the Predator Vision effect.

    vision_swap.ogg
        Sound effect available for vision transitions.
"""

# =============================================================================
# Imports
# =============================================================================

import time

import pygame
from pygame import RLEACCEL

from PygameShader.shader import (
    bluescale,
    shader_bloom_fast1,
    redscale,
    bpf,
)
from PygameShader.shader_gpu import (
    predator_gpu,
    grid_block,
)


# =============================================================================
# Pygame Initialization
# =============================================================================

pygame.init()
pygame.font.init()

# Font used by the FPS counter.
font = pygame.font.SysFont("Arial", 15)


# =============================================================================
# Display Configuration
# =============================================================================

WIDTH = 800
HEIGHT = 600

SCREEN = pygame.display.set_mode(
    (WIDTH, HEIGHT),
    32
)


# =============================================================================
# Utility Functions
# =============================================================================

def show_fps(screen_, fps_, avg_) -> list:
    """
    Display the current and average CPU frame rate.

    Parameters
    ----------
    screen_ : pygame.Surface
        Destination surface on which the FPS information is rendered.

    fps_ : float
        Current FPS value.

    avg_ : list
        List containing previously measured FPS values.

    Returns
    -------
    list
        Updated FPS history containing at most the latest 10 samples.
    """

    # Format the current FPS value.
    fps = f"CPU fps:{fps_:.3f}"

    # Calculate the average FPS from the stored samples.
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

    # Keep only a limited number of FPS samples.
    if len(avg_) > 10:
        avg_ = avg_[10:]

    return avg_


# =============================================================================
# Image Loading
# =============================================================================

try:
    IMAGE = pygame.image.load(
        "../Assets/city.jpg"
    ).convert()
except FileNotFoundError:
    raise FileNotFoundError(
        "\nImage file city.jpg is missing from the Assets directory."
    )

# Resize the source image to match the display resolution.
IMAGE = pygame.transform.smoothscale(
    IMAGE,
    (WIDTH, HEIGHT)
)

# Preserve the original image so the shader effects can be reset
# after every frame.
IMAGE_COPY = IMAGE.copy()


# =============================================================================
# Predator Vision Grid
# =============================================================================

# Precompute the GPU block grid used by the Predator Vision effect.
grid, block = grid_block(
    IMAGE.get_width(),
    IMAGE.get_height()
)


# =============================================================================
# Sound Loading
# =============================================================================

try:
    pred = pygame.mixer.Sound(
        "../Assets/predator.ogg"
    )
except FileNotFoundError:
    raise FileNotFoundError(
        "\nSound file predator.ogg is missing from the Assets directory."
    )

try:
    vision_swap = pygame.mixer.Sound(
        "../Assets/vision_swap.ogg"
    )
except FileNotFoundError:
    raise FileNotFoundError(
        "\nSound file vision_swap.ogg is missing from the Assets directory."
    )


# =============================================================================
# Demo State
# =============================================================================

# Current animation frame.
FRAME = 0

# Pygame clock used for FPS measurement and frame timing.
CLOCK = pygame.time.Clock()

# Main application loop state.
GAME = True

# FPS history.
avg = []

# Track whether each sound/effect transition has already been triggered.
pred_play = False
vision_swap_play = False
vision_swap_play1 = False
vision_swap_play2 = False


# =============================================================================
# Bloom Threshold Animation
# =============================================================================

# Initial bloom threshold.
bl = 50

# Bloom threshold direction.
#
#     +1 -> increase threshold
#     -1 -> decrease threshold
vbl = 1


# Store the start time of the current Predator Vision cycle.
ti = time.time()


# =============================================================================
# Main Demo Loop
# =============================================================================

while GAME:

    # Process pending Pygame events.
    pygame.event.pump()

    for event in pygame.event.get():

        # Read the current keyboard state.
        keys = pygame.key.get_pressed()

        # Escape exits the demo.
        if keys[pygame.K_ESCAPE]:
            GAME = False
            break

    # -------------------------------------------------------------------------
    # Phase 1: GPU Predator Vision
    # -------------------------------------------------------------------------

    if 0 < time.time() - ti < 9:

        # Start the Predator sound once when entering this phase.
        if not pred_play:
            pred.play()

        # Apply the GPU-based Predator Vision effect.
        IMAGE = predator_gpu(
            IMAGE,
            grid,
            block,
            bloom_smooth=2,
            bloom_threshold=bl,
            inv_colormap=True,
            blend=pygame.BLEND_RGB_MAX,
            bloom_flag=pygame.BLEND_RGB_ADD
        )

        pred_play = True

    # -------------------------------------------------------------------------
    # Phase 2: Blue Vision
    # -------------------------------------------------------------------------

    elif 9 <= time.time() - ti < 16:

        # Restart the Predator sound when entering this phase.
        if vision_swap_play is False:
            pred.stop()
            pred.play()

        # Apply bloom followed by blue color scaling.
        shader_bloom_fast1(
            IMAGE,
            smooth_=4,
            threshold_=bl,
            flag_=pygame.BLEND_RGB_ADD,
            saturation_=True
        )

        bluescale(IMAGE)

        vision_swap_play = True

    # -------------------------------------------------------------------------
    # Phase 3: Red Vision
    # -------------------------------------------------------------------------

    elif 16 <= time.time() - ti < 22:

        # Restart the Predator sound when entering this phase.
        if vision_swap_play1 is False:
            pred.stop()
            pred.play()

        # Apply bloom followed by red color scaling.
        shader_bloom_fast1(
            IMAGE,
            smooth_=4,
            threshold_=bl,
            flag_=pygame.BLEND_RGB_ADD,
            saturation_=True
        )

        redscale(IMAGE)

        vision_swap_play1 = True

    # -------------------------------------------------------------------------
    # Phase 4: Standard Bloom
    # -------------------------------------------------------------------------

    elif 22 <= time.time() - ti < 30:

        # Restart the Predator sound when entering this phase.
        if vision_swap_play2 is False:
            pred.stop()
            pred.play()

        # Apply the standard bloom effect.
        shader_bloom_fast1(
            IMAGE,
            smooth_=4,
            threshold_=bl,
            flag_=pygame.BLEND_RGB_ADD,
            saturation_=True
        )

        vision_swap_play2 = True

    # -------------------------------------------------------------------------
    # Restart Demo Cycle
    # -------------------------------------------------------------------------

    else:
        # Stop the current sound and restart the animation timer.
        pred.stop()

        ti = time.time()

        # Reset phase state flags.
        vision_swap_play = False
        vision_swap_play1 = False
        vision_swap_play2 = False

    # -------------------------------------------------------------------------
    # Display
    # -------------------------------------------------------------------------

    # Display the processed image.
    SCREEN.blit(
        IMAGE,
        (0, 0)
    )

    # -------------------------------------------------------------------------
    # Animate Bloom Threshold
    # -------------------------------------------------------------------------

    # Reverse the animation when the upper limit is reached.
    if bl >= 50:
        vbl = -1
        bl = 50

    # Reverse the animation when the lower limit is reached.
    elif bl <= 0:
        bl = 0
        vbl = 1

    # Update the bloom threshold.
    bl += vbl

    # -------------------------------------------------------------------------
    # FPS Counter
    # -------------------------------------------------------------------------

    # Get the current measured FPS.
    t = CLOCK.get_fps()

    # Store the current FPS sample.
    avg.append(t)

    # Update and display the FPS counter.
    avg = show_fps(
        SCREEN,
        t,
        avg
    )

    # Limit/update the Pygame clock.
    CLOCK.tick()

    # Increment the frame counter.
    FRAME += 1

    # Present the completed frame.
    pygame.display.flip()

    # Restore the original image before processing the next frame.
    IMAGE = IMAGE_COPY.copy()


# =============================================================================
# Shutdown
# =============================================================================

pygame.quit()