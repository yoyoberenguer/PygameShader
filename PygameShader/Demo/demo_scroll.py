
"""
PygameShader DEMO - Scrolling Background with Film Overlay
=============================================================

FUNCTIONAL DESCRIPTION
-----------------------
This demonstration creates a continuously scrolling background effect using
the PygameShader ``scroll_surface`` utility.

A space-themed background image is progressively displaced in both the
horizontal and vertical directions. A transparent film-strip image is then
rendered over the scrolling background to create a fixed foreground overlay.

The scrolling velocity is continuously modified during the demonstration.
When either velocity component reaches its positive or negative limit, the
corresponding direction is reversed. This produces a continuous back-and-forth
scrolling motion.

The background itself is replaced by the surface returned from
``scroll_surface`` on every frame, allowing the scrolling operation to
accumulate over time.

FUNCTIONAL PIPELINE
-------------------
1. Initialize pygame and create the display surface.
2. Load the space background image.
3. Resize the background to the display resolution.
4. Load the transparent film-strip overlay.
5. Resize the overlay to the display resolution.
6. Initialize the scrolling position/velocity vectors.
7. Process keyboard and pygame events.
8. Scroll the background according to the current velocity.
9. Clear the display.
10. Draw the scrolling background.
11. Draw the film-strip overlay over the background.
12. Update the scrolling velocity.
13. Reverse each velocity component when its configured limit is reached.
14. Present the completed frame.
15. Continue until the Escape key is pressed.

SCROLLING MODEL
---------------
Two pygame.Vector2 objects are used:

v
    Current scrolling displacement/velocity values supplied to
    ``scroll_surface``.

dv
    Increment applied to ``v`` every frame.

The components of ``v`` are constrained to the interval [-10, 10].
When either component reaches one of these limits, the corresponding
component of ``dv`` is multiplied by -1, reversing its direction.

This creates a smooth oscillating scrolling motion rather than an
unidirectional continuous scroll.

FOREGROUND OVERLAY
------------------
The ``film_strip2.png`` image is loaded with per-pixel alpha transparency.

It is rendered after the scrolling background, which keeps the film-strip
fixed relative to the display while the space texture moves underneath it.

INPUT
-----
ESC
    Terminates the demonstration.

PERFORMANCE
-----------
The pygame clock is used to measure the current frame rate and regulate the
rendering loop.

The current FPS and display resolution are displayed in the window caption.

DISPLAY
-------
Resolution: 800 x 600 pixels
Display mode: pygame.SCALED

REQUIREMENTS
------------
- Python
- pygame
- PygameShader
- space1.jpg
- film_strip2.png

ASSET LOCATION
--------------
The image assets are expected to be located in the ``../Assets`` directory
relative to the demonstration script.

PURPOSE
-------
This demonstration illustrates a simple scrolling texture effect and shows
how a moving background can be combined with a static transparent overlay.

It is primarily intended to demonstrate the behavior of
``PygameShader.misc.scroll_surface`` and its use within a real-time pygame
rendering loop.
"""

# Import pygame for display creation, image loading, event processing,
# vector mathematics and frame-rate management.
import pygame

# Import the PygameShader package.
#
# The package itself is not directly referenced below, but importing it
# ensures that the PygameShader environment is available for the demo.
import PygameShader

# Import the surface-scrolling utility.
from PygameShader.misc import scroll_surface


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
# Load and prepare the background texture.
# --------------------------------------------------------------------------

try:
    # Load the space background image and convert it to a 24-bit surface.
    BACKGROUND = pygame.image.load(
        "../Assets/space1.jpg"
    ).convert(24)
except FileNotFoundError:
    # Report a clear error if the required background image is unavailable.
    raise FileNotFoundError(
        "\nImage file space1.jpg is missing from the Assets directory."
    )

# Resize the background so that it matches the logical display resolution.
BACKGROUND = pygame.transform.smoothscale(
    BACKGROUND,
    (WIDTH, HEIGHT)
)


# --------------------------------------------------------------------------
# Load and prepare the foreground film-strip overlay.
# --------------------------------------------------------------------------

try:
    # Load the film-strip image while preserving its alpha channel.
    #
    # The transparency allows the scrolling background to remain visible
    # through the transparent portions of the overlay.
    FILM = pygame.image.load(
        "../Assets/film_strip2.png"
    ).convert_alpha()
except FileNotFoundError:
    # Report a clear error if the overlay image is unavailable.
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

# Draw the initial background before entering the main loop.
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

# Horizontal change applied to the scrolling value every frame.
dx = 0.01

# Vertical change applied to the scrolling value every frame.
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
    # This keeps pygame's event queue responsive even though the individual
    # events are processed below.
    pygame.event.pump()

    # Retrieve and process all pending pygame events.
    for event in pygame.event.get():

        # Read the current keyboard state.
        #
        # The keyboard state is checked for every event iteration.
        keys = pygame.key.get_pressed()

        # Exit the demonstration when Escape is pressed.
        if keys[pygame.K_ESCAPE]:
            GAME = False
            break

    # Retrieve the current frame rate.
    #
    # The value is primarily used for monitoring and is also reflected in
    # the window caption later in the loop.
    t = CLOCK.get_fps()

    # Clear the display before drawing the next frame.
    #
    # This ensures that no pixels from the previous frame remain visible
    # outside the surfaces being rendered.
    SCREEN.fill(
        (10, 10, 10)
    )

    # Scroll the background surface according to the current velocity.
    #
    # scroll_surface() returns the updated surface, which becomes the new
    # background used by the following frame.
    BACKGROUND = scroll_surface(
        BACKGROUND,
        v.x,
        v.y
    )

    # Draw the updated scrolling background.
    SCREEN.blit(
        BACKGROUND,
        (0, 0)
    )

    # Draw the film-strip overlay.
    #
    # Because FILM is not modified by the scrolling operation, it remains
    # fixed relative to the display.
    SCREEN.blit(
        FILM,
        (0, 0)
    )

    # Update the horizontal scrolling value.
    v += dv

    # Reverse horizontal scrolling when the positive or negative limit
    # is reached.
    if v.x > 10 or v.x < -10:
        dv.x *= -1

    # Reverse vertical scrolling when the positive or negative limit
    # is reached.
    if v.y > 10 or v.y < -10:
        dv.y *= -1

    # Present the completed frame on the display.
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

