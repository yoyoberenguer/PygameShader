"""
===============================================================================
PygameShader CPU MAGNIFYING GLASS DEMONSTRATION
===============================================================================

Author:
    Yoann Berenguer

Description:
    This example demonstrates a CPU-based magnifying glass effect using the
    PygameShader fisheye transformation.

    The effect simulates a real optical magnifying lens by extracting a portion
    of the original image around the mouse cursor, applying a fisheye distortion
    model, and rendering the enlarged region back onto the display.

    The fisheye transformation is generated once as a lookup table and reused
    every frame. This avoids recalculating distortion operations during rendering
    and improves performance.

How it works:
    1. Load and resize the source image.
    2. Create a fisheye lookup table using generate_fisheye_map().
    3. Extract a 400x400 region around the mouse position.
    4. Apply the fisheye transformation.
    5. Render the magnified region over the original image.
    6. Update continuously with interactive controls.

Controls:
    ESC
        Exit the demonstration.

    NUMPAD +
        Increase fisheye curvature.

    NUMPAD -
        Decrease fisheye curvature.

    Q
        Decrease zoom factor.

    A
        Increase zoom factor.

    W / E
        Move the fisheye center horizontally.

    Mouse
        Move the magnifying glass.

Technical details:
    - The fisheye model is precomputed in a NumPy lookup table.
    - Rendering uses coordinate lookup instead of recalculating distortion.
    - No OpenGL or GPU shader pipeline is required.
    - The transformation is executed on the CPU.

Requirements:
    - Python 3.x
    - pygame
    - numpy
    - PygameShader

===============================================================================
"""

try:
    from PygameShader.shader import *
except ImportError:
    raise ImportError(
        "\nPygameShader library is missing on your system."
        "\nTry:"
        "\n   C:\\pip install PygameShader"
    )

try:
    import numpy
except ImportError:
    raise ImportError(
        "\nNumPy library is missing on your system."
        "\nTry:"
        "\n   C:\\pip install numpy"
    )

try:
    import pygame
    from pygame import Vector2
except ImportError:
    raise ImportError(
        "\nPygame library is missing on your system."
        "\nTry:"
        "\n   C:\\pip install pygame"
    )

try:
    from PygameShader.misc import *
except ImportError:
    raise ImportError(
        "\nPygameShader misc module is missing."
    )

pygame.init()
pygame.font.init()

font = pygame.font.SysFont("Arial", 15)


def show_fps(screen_, fps_, avg_) -> list:
    """
    Display FPS information in the upper-left corner.

    Parameters
    ----------
    screen_ : pygame.Surface
        Destination display surface.

    fps_ : float
        Current frame rate.

    avg_ : list
        FPS history buffer.

    Returns
    -------
    list
        Updated FPS history buffer.
    """

    # Display current FPS.
    fps = f"fps:{fps_:.3f} move your mouse"

    fps_text = font.render(
        fps,
        True,
        pygame.Color("coral")
    )

    screen_.blit(
        fps_text,
        (10, 0)
    )

    # Calculate average FPS.
    av = sum(avg_) / len(avg_) if len(avg_) else 0

    if av:
        avg_text = font.render(
            f"avg:{av:.3f}",
            True,
            pygame.Color("coral")
        )

        screen_.blit(
            avg_text,
            (250, 0)
        )

    # Limit FPS history size.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


# Display configuration.
width = 800
height = 800

SCREENRECT = pygame.Rect(
    0,
    0,
    width,
    height
)

SCREEN = pygame.display.set_mode(
    SCREENRECT.size,
    32
)

# Load source image.
try:
    BCK = pygame.image.load(
        "../Assets/img.jpg"
    ).convert()

except FileNotFoundError:
    raise FileNotFoundError(
        "\nImage file img.jpg is missing from the Assets directory."
    )

# Resize image to screen size.
BCK = pygame.transform.smoothscale(
    BCK,
    (width, height)
)

# Cache pygame functions to reduce lookup overhead.
clock = pygame.time.Clock()

# event_pump = pygame.event.pump
event_get = pygame.event.get
get_key = pygame.key.get_pressed


# Create fisheye lookup table.
#
# Each entry contains the source pixel coordinate used during transformation.
fisheye_model = numpy.ndarray(
    (400, 400, 2),
    dtype=numpy.uint32,
    order="C"
)

# Create magnifying glass surface.
surface_mag = pygame.Surface(
    (400, 400)
)

# Current mouse position.
MOUSE_POS = Vector2(
    0,
    0
)

# Lens parameters.
#
# xr controls distortion curvature.
# xz controls zoom amount.
xr = 0.3
xz = 1.0

# Initial fisheye center.
centre_x = 200
centre_y = 200

# Generate initial fisheye lookup table.
generate_fisheye_map(
    fisheye_model,
    centre_x,
    centre_y,
    xz,
    xr
)

avg = []
STOP_GAME = True


while STOP_GAME:

    # event_pump()

    keys = get_key()

    for event in event_get():

        # Exit program.
        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

        # Increase curvature.
        elif keys[pygame.K_KP_PLUS]:
            xr += 0.01

        # Decrease curvature.
        elif keys[pygame.K_KP_MINUS]:
            xr -= 0.01

        # Decrease zoom.
        elif keys[pygame.K_q]:
            xz -= 0.01

        # Increase zoom.
        elif keys[pygame.K_a]:
            xz += 0.01

        # Move fisheye center.
        elif keys[pygame.K_w]:
            centre_x -= 1

        elif keys[pygame.K_e]:
            centre_x += 1

        # Update lens position.
        if event.type == pygame.MOUSEMOTION:

            MOUSE_POS = Vector2(
                event.pos
            )

            # Keep lens inside display area.
            if MOUSE_POS.x < 0:
                MOUSE_POS.x = 0

            elif MOUSE_POS.x > width:
                MOUSE_POS.x = width

            if MOUSE_POS.y < 0:
                MOUSE_POS.y = 0

            elif MOUSE_POS.y > height:
                MOUSE_POS.y = height

    # Draw original image.
    SCREEN.blit(
        BCK,
        (0, 0)
    )

    # Extract image area under lens.
    surface_mag.blit(
        BCK,
        (0, 0),
        (
            MOUSE_POS.x - 200,
            MOUSE_POS.y - 200,
            400,
            400
        )
    )

    # Apply fisheye transformation.
    fisheye(
        surface_mag,
        fisheye_model
    )

    # Draw magnified image.
    SCREEN.blit(
        surface_mag,
        (
            MOUSE_POS.x - 200,
            MOUSE_POS.y - 200
        )
    )

    # FPS calculation.
    clock.tick()

    fps = clock.get_fps()

    avg.append(fps)

    avg = show_fps(
        SCREEN,
        fps,
        avg
    )

    pygame.display.flip()

    pygame.display.set_caption(
        "CPU Magnifying Glass %.2f fps (%sx%s) curvature %.2f"
        % (
            fps,
            width,
            height,
            xr
        )
    )

pygame.quit()