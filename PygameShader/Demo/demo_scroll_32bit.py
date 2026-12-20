
"""
PygameShader DEMO - In-Place 32-bit Image Scrolling
=====================================================

FUNCTIONAL DESCRIPTION
-----------------------
This demonstration creates a continuously scrolling background effect using
the PygameShader ``scroll_inplace`` utility.

A 32-bit PNG image with an alpha channel is used as the scrolling background.
Unlike a scrolling function that returns a new surface, ``scroll_inplace()``
modifies the supplied pygame.Surface directly in memory.

A transparent film-strip image is rendered as a fixed foreground overlay.
The background moves underneath this overlay while the film strip remains
stationary relative to the display.

The scrolling velocity is continuously modified during the demonstration.
When either velocity component reaches its positive or negative limit, the
corresponding velocity increment is reversed. This produces a smooth,
oscillating scrolling motion in both directions.

FUNCTIONAL PIPELINE
-------------------
1. Initialize pygame and create the display surface.
2. Load the 32-bit PNG background with its alpha channel preserved.
3. Resize the background to the display resolution.
4. Load the transparent film-strip overlay.
5. Resize the overlay to the display resolution.
6. Initialize the scrolling velocity vectors.
7. Process pygame events and keyboard input.
8. Scroll the background directly in-place using ``scroll_inplace``.
9. Draw the modified background onto the display.
10. Draw the fixed film-strip overlay.
11. Update the scrolling velocity.
12. Reverse each velocity component when its limit is reached.
13. Present the completed frame.
14. Repeat until the Escape key is pressed.

IN-PLACE SCROLLING
------------------
The main difference between this demonstration and a version using
``scroll_surface`` is the way the background is updated.

``scroll_surface(surface, dx, dy)``
    Returns a scrolling surface, which can then replace the original
    surface reference.

``scroll_inplace(surface, dx, dy)``
    Modifies the supplied surface directly and does not require replacing
    the surface object.

The in-place implementation is useful when the same pygame.Surface should
be reused throughout the rendering loop and can avoid allocating or
returning an additional surface for every frame.

32-BIT IMAGE
------------
The background is loaded using ``convert_alpha()``, preserving its per-pixel
alpha channel.

This produces a surface suitable for working with 32-bit RGBA image data.

INPUT
-----
ESC
    Terminates the demonstration.

FOREGROUND OVERLAY
------------------
The ``film_strip2.png`` image is also loaded using ``convert_alpha()`` so
that its transparent regions remain transparent when rendered over the
scrolling background.

The overlay is drawn after the background and therefore remains fixed while
the background moves underneath it.

SCROLLING MODEL
---------------
Two pygame.Vector2 objects are used:

v
    Current scrolling displacement values supplied to ``scroll_inplace``.

dv
    Increment applied to ``v`` after each frame.

Both components of ``v`` are constrained to approximately [-10, 10].
When either component reaches its limit, the corresponding component of
``dv`` is multiplied by -1, reversing its direction.

DISPLAY
-------
Resolution: 800 x 600 pixels
Display mode: pygame.SCALED

REQUIREMENTS
------------
- Python
- pygame
- PygameShader
- px.png
- film_strip2.png

ASSET LOCATION
--------------
The image assets are expected to be located in the ``../Assets`` directory
relative to the demonstration script.

PURPOSE
-------
This demonstration is intended to show how PygameShader can perform
high-frequency scrolling directly on an existing pygame.Surface.

It specifically demonstrates the use of ``scroll_inplace`` with a 32-bit
RGBA image while combining the result with a static transparent overlay.
"""

# Import pygame for display creation, image loading, event handling,
# vector mathematics and frame-rate management.
import pygame

# Import pixels3d for direct access to pygame surface RGB pixel data.
#
# It is imported here as part of the surfarray utilities used by this demo
# and can also be useful when inspecting or extending the implementation.
from pygame.surfarray import pixels3d

# Import the PygameShader package.
#
# The package itself is not referenced directly below, but importing it
# ensures that the PygameShader environment is available to the demo.
import PygameShader

# Import the in-place scrolling utilities.
#
# scroll_inplace() modifies a pygame.Surface directly.
# roll3d_inplace() provides a related in-place operation for 3D arrays and
# is imported here for compatibility with the original demonstration.
from PygameShader.misc import (
    scroll_inplace,
    roll3d_inplace
)


# --------------------------------------------------------------------------
# Display configuration.
# --------------------------------------------------------------------------

# Define the logical display resolution.
WIDTH = 800
HEIGHT = 600

# Create the pygame display surface.
#
# pygame.SCALED allows pygame to scale the logical rendering resolution
# to the actual window size.
SCREEN = pygame.display.set_mode(
    (WIDTH, HEIGHT),
    pygame.SCALED
)


# --------------------------------------------------------------------------
# Load and prepare the 32-bit background image.
# --------------------------------------------------------------------------

try:
    # Load the PNG background while preserving its alpha channel.
    #
    # convert_alpha() creates a display-compatible surface with per-pixel
    # alpha support.
    BACKGROUND = pygame.image.load(
        "../Assets/px.png"
    ).convert_alpha()
except FileNotFoundError:
    # Report a clear error if the required background image is unavailable.
    #
    # The original message referred to "space1.jpg"; it has been corrected
    # here so that the reported filename corresponds to the actual asset.
    raise FileNotFoundError(
        "\nImage file px.png is missing from the Assets directory."
    )

# Resize the background to match the logical display resolution.
BACKGROUND = pygame.transform.smoothscale(
    BACKGROUND,
    (WIDTH, HEIGHT)
)


# --------------------------------------------------------------------------
# Load and prepare the foreground film-strip overlay.
# --------------------------------------------------------------------------

try:
    # Load the film-strip image while preserving its alpha channel.
    FILM = pygame.image.load(
        "../Assets/film_strip2.png"
    ).convert_alpha()
except FileNotFoundError:
    # Report a clear error when the overlay image cannot be found.
    raise FileNotFoundError(
        "\nImage file film_strip2.png is missing from the Assets directory."
    )

# Resize the film-strip overlay to match the display resolution.
FILM = pygame.transform.smoothscale(
    FILM,
    (WIDTH, HEIGHT)
)


# --------------------------------------------------------------------------
# Initialize the main loop and frame-rate controller.
# --------------------------------------------------------------------------

# Frame counter used by the demonstration.
FRAME = 0

# Create the pygame clock used for frame-rate measurement and timing.
CLOCK = pygame.time.Clock()

# Main loop control flag.
GAME = True


# --------------------------------------------------------------------------
# Initial rendering.
# --------------------------------------------------------------------------

# Draw the initial background before entering the main rendering loop.
SCREEN.blit(
    BACKGROUND,
    (0, 0)
)


# --------------------------------------------------------------------------
# Initialize scrolling parameters.
# --------------------------------------------------------------------------

# Initial horizontal scrolling value.
x = -1

# Initial vertical scrolling value.
y = 1

# Store the current scrolling displacement in a Vector2.
v = pygame.math.Vector2(
    x,
    y
)

# Horizontal increment applied to the scrolling value every frame.
dx = 0.01

# Vertical increment applied to the scrolling value every frame.
dy = 0.01

# Store the scrolling increments in a Vector2.
dv = pygame.math.Vector2(
    dx,
    dy
)


# --------------------------------------------------------------------------
# Main rendering loop.
# --------------------------------------------------------------------------

while GAME:

    # Process pending pygame events.
    #
    # Calling event.pump() keeps pygame's internal event state updated.
    # pygame.event.pump()

    # Retrieve and process all pending pygame events.
    for event in pygame.event.get():

        # Read the current keyboard state.
        keys = pygame.key.get_pressed()

        # Exit the demonstration when Escape is pressed.
        if keys[pygame.K_ESCAPE]:
            GAME = False
            break

    # Retrieve the current frame rate.
    #
    # This value is primarily used for performance monitoring.
    t = CLOCK.get_fps()

    # Clear the display before drawing the next frame.
    SCREEN.fill(
        (50, 10, 10)
    )

    # ----------------------------------------------------------------------
    # In-place background scrolling.
    # ----------------------------------------------------------------------
    #
    # scroll_inplace() directly modifies BACKGROUND.
    #
    # Unlike a function that returns a new surface, the BACKGROUND object
    # itself remains the same pygame.Surface throughout the demonstration.
    scroll_inplace(
        BACKGROUND,
        v.x,
        v.y
    )

    # Draw the modified background onto the display.
    SCREEN.blit(
        BACKGROUND,
        (0, 0)
    )

    # Draw the film-strip overlay after the background.
    #
    # FILM remains unchanged and therefore stays fixed relative to the
    # display while the background moves underneath it.
    SCREEN.blit(
        FILM,
        (0, 0)
    )

    # ----------------------------------------------------------------------
    # Update scrolling velocity.
    # ----------------------------------------------------------------------

    # Apply the velocity increment to both scrolling components.
    v += dv

    # Reverse horizontal acceleration when the horizontal scrolling value
    # reaches either boundary.
    if v.x > 10 or v.x < -10:
        dv.x *= -1

    # Reverse vertical acceleration when the vertical scrolling value
    # reaches either boundary.
    if v.y > 10 or v.y < -10:
        dv.y *= -1

    # Present the completed frame.
    pygame.display.flip()

    # Update the frame-rate controller.
    CLOCK.tick()

    # Increment the frame counter.
    FRAME += 1

    # Update the window caption with the current FPS and display resolution.
    pygame.display.set_caption(
        "Test scroll effect %s fps "
        "(%sx%s)"
        % (
            round(CLOCK.get_fps(), 2),
            WIDTH,
            HEIGHT
        )
    )


# --------------------------------------------------------------------------
# Shutdown.
# --------------------------------------------------------------------------

# Properly terminate pygame after leaving the main loop.
pygame.quit()

