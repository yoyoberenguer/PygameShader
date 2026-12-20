
"""
PygameShader DEMO - Rain / Water Droplet Refraction Effect
============================================================

FUNCTIONAL DESCRIPTION
-----------------------
This demonstration creates an animated rain effect over a background image
using the PygameShader fisheye transformation.

Each rain droplet is represented by a small temporary pygame.Surface. The
portion of the background located underneath the droplet is copied into this
surface and transformed using a precomputed fisheye footprint. The resulting
distortion simulates the optical refraction produced by a water droplet
running over a glass surface, such as a window or camera lens.

The droplets continuously move downward while receiving a small random
horizontal displacement. Once a droplet leaves the visible screen area, it
is removed from the active sprite collection and replaced by a new droplet.

FUNCTIONAL PIPELINE
-------------------
1. Load and resize the background image.
2. Apply a Gaussian blur to the background to simulate a distant scene
   viewed through a wet window.
3. Generate a fisheye transformation model for every water droplet.
4. Copy the corresponding background pixels into the droplet surface.
5. Apply the fisheye transformation to simulate optical refraction.
6. Draw the distorted droplet surface back onto the display.
7. Move the droplets vertically and randomly along the horizontal axis.
8. Remove droplets that completely leave the display.
9. Maintain a maximum number of active droplets.
10. Display the current and average rendering frame rate.

MAIN COMPONENTS
---------------
water_droplet
    Stores the dimensions, fisheye transformation model, temporary surface,
    position and velocity of an individual water droplet.

water_drop()
    Updates and renders all active droplets and removes droplets that have
    left the visible screen.

fisheye_footprint()
    Precomputes the coordinate mapping used by the fisheye distortion.

fisheye()
    Applies the precomputed fisheye transformation to a pygame.Surface.

show_fps()
    Displays the current and averaged frame rate.

REQUIREMENTS
------------
- Python
- pygame
- numpy
- PygameShader
- A background image named "city.jpg" in the "../Assets" directory.

CONTROLS
--------
ESC
    Exit the demonstration.

DISPLAY
-------
Resolution: 800 x 800 pixels
Maximum active droplets: 30

The program is intended as a demonstration of PygameShader's image
transformation capabilities rather than as a physically accurate simulation
of fluid dynamics or optical refraction.
"""

# Import the PygameShader shader functions.
try:
    from PygameShader.shader import *
except ImportError:
    raise ImportError(
        "\n library is missing on your system."
        "\nTry: \n   C:\\pip install PygameShader on a window command prompt."
    )

# Import NumPy and the uint8 type used by image-processing routines.
try:
    import numpy
    from numpy import uint8
except ImportError:
    raise ImportError(
        "\n library is missing on your system."
        "\nTry: \n   C:\\pip install numpy on a window command prompt."
    )

# PYGAME IS REQUIRED.
# Import pygame objects used by the demonstration.
try:
    import pygame
    from pygame import (
        Surface,
        RLEACCEL,
        QUIT,
        K_SPACE,
        BLEND_RGB_ADD,
        BLEND_RGB_MIN
    )
except ImportError:
    raise ImportError(
        "\n library is missing on your system."
        "\nTry: \n   C:\\pip install pygame on a window command prompt."
    )

# Import miscellaneous PygameShader helper functions.
try:
    from PygameShader.misc import *
except ImportError:
    raise ImportError(
        "\n library is missing on your system."
    )

# Import Python's random number generator and randint helper.
import random
from random import randint

# Import the Gaussian blur implementation used to blur the background.
from PygameShader.gaussianBlur5x5 import blur

# Initialize the pygame font subsystem before creating the FPS font.
pygame.font.init()

# Font used to display performance information.
font = pygame.font.SysFont("Arial", 15)

# List containing all currently active water droplets.
sprites = []


def show_fps(screen_, fps_, avg_) -> list:
    """
    Display the current and average frame rate on the screen.

    The current FPS value is displayed in the upper-left corner of the
    destination surface. When FPS history is available, its arithmetic
    average is calculated and displayed beside the current FPS.

    The FPS history is periodically truncated to prevent it from growing
    indefinitely during long-running demonstrations.

    Parameters
    ----------
    screen_ : pygame.Surface
        Destination surface on which the FPS information is rendered.

    fps_ : float
        Current measured frame rate.

    avg_ : list[float]
        History of previously measured frame rates.

    Returns
    -------
    list[float]
        Updated FPS history.

    Notes
    -----
    The destination surface is modified in-place.
    """

    # Format the current FPS value with three decimal places.
    fps = f"fps:{fps_:.3f}"

    # Calculate the average FPS when historical measurements are available.
    av = sum(avg_) / len(avg_) if avg_ else 0

    # Render and display the current FPS value.
    fps_text = font.render(
        fps,
        True,
        pygame.Color("coral")
    )
    screen_.blit(fps_text, (10, 0))

    # Render and display the average FPS when a valid value exists.
    if av != 0:
        avg_text = font.render(
            f"avg:{av:.3f}",
            True,
            pygame.Color("coral")
        )
        screen_.blit(avg_text, (100, 0))

    # Keep only the most recent FPS measurements.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


class water_droplet(object):
    """
    Represent a single animated water droplet.

    Each droplet owns a precomputed fisheye transformation model and a
    temporary pygame.Surface containing the portion of the display affected
    by the droplet.

    The fisheye transformation bends and displaces the pixels contained
    within the droplet surface, simulating optical refraction through a
    curved water droplet.

    Attributes
    ----------
    size : pygame.Vector2
        Width and height of the visible droplet region.

    model : numpy.ndarray
        Precomputed fisheye coordinate mapping used to distort the droplet.

    surf : pygame.Surface
        Temporary surface containing the image region covered by the droplet.

    pos : pygame.Vector2
        Current position of the droplet on the display.

    dv : pygame.Vector2
        Droplet velocity. The vertical component controls falling speed.
    """

    def __init__(
        self,
        size_x: int,
        size_y: int,
        dx: float,
        dy: float,
        x: int,
        y: int
    ):
        """
        Initialize a water droplet.

        Parameters
        ----------
        size_x : int
            Width of the droplet in pixels.

        size_y : int
            Height of the droplet in pixels.

        dx : float
            Additional horizontal size used when creating the fisheye model
            and temporary surface.

        dy : float
            Additional vertical size used when creating the fisheye model
            and temporary surface.

        x : int
            Initial horizontal position on the display.

        y : int
            Initial vertical position on the display.
        """

        # Store the visible droplet dimensions.
        self.size = pygame.Vector2(size_x, size_y)

        # Precompute the fisheye coordinate mapping.
        #
        # The center of the transformation is positioned at the center of
        # the droplet surface.
        self.model = fisheye_footprint(
            size_x + dx,
            size_y + dy,
            int(size_x + dx) >> 1,
            int(size_y + dy) >> 1
        )

        # Allocate the temporary surface used to process the droplet region.
        self.surf = pygame.Surface(
            (size_x + dx, size_y + dy)
        )

        # Store the current screen position of the droplet.
        self.pos = pygame.Vector2(x, y)

        # Initialize the droplet velocity.
        #
        # The vertical component is randomly selected to give droplets
        # different falling speeds. Horizontal movement is added separately
        # by water_drop().
        self.dv = pygame.Vector2(
            0,
            randint(2, 15)
        )


def water_drop(sprite, SCREEN):
    """
    Update and render all active water droplets.

    Each droplet is moved according to its velocity and receives a small
    random horizontal displacement. The corresponding screen region is then
    copied into the droplet's temporary surface.

    The copied region is transformed using the droplet's precomputed fisheye
    model and drawn back onto the display, creating the appearance of
    refractive water moving across the screen.

    Droplets that completely leave the visible display are removed from the
    supplied sprite list.

    Parameters
    ----------
    sprite : list[water_droplet]
        Collection of active water droplets.

    SCREEN : pygame.Surface
        Destination display surface.

    Notes
    -----
    Both the sprite list and SCREEN surface are modified in-place.
    """

    # Process every active water droplet.
    for s in sprite:

        # Update the droplet position using its velocity.
        s.pos += s.dv

        # Add a small random horizontal displacement to simulate natural
        # irregular movement of the water droplet.
        s.pos.x += randint(-5, 5)

        # Copy the screen region covered by the droplet into its temporary
        # surface. This provides the source pixels for the distortion.
        s.surf.blit(
            SCREEN,
            (0, 0),
            (
                s.pos.x,
                s.pos.y,
                s.size.x,
                s.size.y
            )
        )

        # Apply the precomputed fisheye transformation.
        fisheye(
            s.surf,
            s.model
        )

        # Draw the distorted droplet surface back onto the display.
        SCREEN.blit(
            s.surf,
            (s.pos.x, s.pos.y)
        )

        # Create a rectangle representing the complete droplet surface.
        rect = s.surf.get_rect()

        # Move the rectangle to the droplet's current screen position.
        rect.topleft = (
            s.pos.x,
            s.pos.y
        )

        # Remove droplets that are no longer completely contained within
        # the visible display area.
        if not SCREEN.get_rect().contains(rect):
            sprite.remove(s)


# --------------------------------------------------------------------------
# Display configuration.
# --------------------------------------------------------------------------

# Set the display resolution.
width = 800
height = 800

# Create a rectangle representing the complete display area.
SCREENRECT = pygame.Rect(
    0,
    0,
    width,
    height
)

# Create the 32-bit pygame display surface.
SCREEN = pygame.display.set_mode(
    SCREENRECT.size,
    32
)

# --------------------------------------------------------------------------
# Load and prepare the background image.
# --------------------------------------------------------------------------

try:
    # Load the background image and convert it to the display pixel format.
    BCK = pygame.image.load(
        "../Assets/city.jpg"
    ).convert()
except FileNotFoundError:
    # Report a clear error when the required image cannot be found.
    raise FileNotFoundError(
        "\nSound file city.jpg is missing from the Assets directory."
    )

# Resize the background image to match the display dimensions.
BCK = pygame.transform.smoothscale(
    BCK,
    (width, height)
)

# Apply a 5x5 Gaussian blur to the background.
#
# The blurred background represents a scene viewed through a wet window
# and also makes the refractive droplets easier to perceive.
blur(
    BCK,
    5
)

# Initialize pygame after preparing the background surface.
pygame.init()

# Create the frame-rate controller.
clock = pygame.time.Clock()

# Frame counter used by the demonstration.
FRAME = 0

# Main loop control flag.
STOP_GAME = True

# Cache frequently used pygame functions locally.
#
# Local references can reduce attribute lookup overhead inside the main
# rendering loop.
event_pump = pygame.event.pump
event_get = pygame.event.get
get_key = pygame.key.get_pressed

# --------------------------------------------------------------------------
# Precompute additional fisheye models and surfaces.
# --------------------------------------------------------------------------
#
# These objects are created here for experimentation or potential use in
# additional effects. They are not required by the current rain loop.

# Create a 200 x 200 fisheye transformation model.
f_model = fisheye_footprint(
    200,
    200,
    100,
    100
)

# Create a smaller 100 x 100 fisheye transformation model.
f_model1 = fisheye_footprint(
    100,
    100,
    50,
    50
)

# Allocate corresponding temporary surfaces.
s_surf = pygame.Surface(
    (200, 200)
)

s_surf1 = pygame.Surface(
    (100, 100)
)

# Draw the initial background onto the display.
SCREEN.blit(
    BCK,
    (0, 0)
)

# Copy the complete display into the first temporary surface.
s_surf.blit(
    SCREEN,
    (0, 0)
)

# Copy a 100 x 100 region from the background into the second surface.
s_surf1.blit(
    SCREEN,
    (0, 0),
    (300, 300, 100, 100)
)

# --------------------------------------------------------------------------
# Initialize demonstration variables.
# --------------------------------------------------------------------------

# Horizontal position variable reserved for additional animation tests.
x = 0

# Initial horizontal displacement.
dx = -20

# Horizontal velocity used by potential additional animation code.
dx_v = 0.1

# Vertical displacement.
dy = 0

# History of measured frame rates.
avg = []

# --------------------------------------------------------------------------
# Main demonstration loop.
# --------------------------------------------------------------------------

while STOP_GAME:

    # Process pending pygame events.
    event_pump()

    # Read the current keyboard state.
    keys = get_key()

    # Process all queued pygame events.
    for event in event_get():

        # Exit the demonstration when the Escape key is pressed.
        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

    # Restore the blurred background before rendering the next frame.
    #
    # This prevents previous droplet distortions from accumulating.
    SCREEN.blit(
        BCK,
        (0, 0)
    )

    # Update and render all active water droplets.
    water_drop(
        sprites,
        SCREEN
    )

    # Limit the frame rate.
    #
    # The very high value allows the demonstration to run as fast as
    # possible on systems capable of exceeding normal display refresh rates.
    clock.tick(10500)

    # Retrieve the measured frame rate.
    t = clock.get_fps()

    # Increment the demonstration frame counter.
    FRAME += 1

    # Create new droplets until the maximum number of active droplets
    # is reached.
    if len(sprites) < 30:

        # Randomize the droplet width.
        dx = randint(
            40,
            80
        )

        # Create a new water droplet.
        #
        # The droplet receives:
        #   - a random width,
        #   - a height larger than its width,
        #   - no additional horizontal padding,
        #   - no additional vertical padding,
        #   - a random horizontal position,
        #   - a starting position at the top of the screen.
        sprites.append(
            water_droplet(
                dx,
                dx + randint(10, 100),
                0,
                0,
                randint(dx, 700),
                0
            )
        )

    # Add the current FPS measurement to the history.
    avg.append(t)

    # Display the current and average FPS values.
    avg = show_fps(
        SCREEN,
        t,
        avg
    )

    # Present the completed frame to the display.
    pygame.display.flip()

    # Update the window caption with the current performance and resolution.
    pygame.display.set_caption(
        "Demo rain effect %s fps (%sx%s)"
        % (
            round(t, 2),
            width,
            height
        )
    )

# Shut down pygame cleanly after leaving the main loop.
pygame.quit()

