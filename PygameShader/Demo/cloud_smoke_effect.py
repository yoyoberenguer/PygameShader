"""
========================================================================
PygameShader SMOKE & CLOUD DEMO
========================================================================

This demo demonstrates a real-time smoke and cloud effect generated
entirely on the CPU using the PygameShader ``cloud_effect`` function.

The effect is created from a continuously evolving cloud/noise field
and rendered over a background image. A custom grayscale heatmap is used
to convert the generated cloud density into RGB colours, while additional
processing can be enabled to produce a brighter, softer and more
voluminous smoke/cloud appearance.

The demo also demonstrates several features of the cloud renderer:

    - CPU-based cloud generation.
    - Procedural cloud/noise animation.
    - Custom RGB heatmap colour mapping.
    - Cloud intensity variation.
    - Smooth cloud filtering.
    - Bloom processing.
    - Fast bloom processing.
    - Bright-pass filtering (BPF).
    - Brightness adjustment.
    - Real-time FPS monitoring.
    - Rendering directly onto a Pygame Surface.

The cloud intensity and BPF threshold are continuously varied during
the demo to create a dynamic smoke-like animation.

Press ``ESC`` to exit the demonstration.

NOTE
----
The effect is intentionally calculated on the CPU and does not require
GPU shaders. Performance therefore depends primarily on the CPU,
image resolution, and the selected cloud-processing parameters.
========================================================================
"""

from random import randint, uniform

try:
    from PygameShader.Fire import cloud_effect
    from PygameShader.misc import create_line_gradient_rgb, rgb_to_int
except ImportError:
    raise ImportError(
        "\n<PygameShader> library is missing on your system."
        "\nTry: \n   C:\\pip install PygameShader on a Windows command prompt."
    )

try:
    import numpy
except ImportError:
    raise ImportError(
        "\n<numpy> library is missing on your system."
        "\nTry: \n   C:\\pip install numpy on a Windows command prompt."
    )

# PYGAME IS REQUIRED
try:
    import pygame
    from pygame import BLEND_RGB_MAX, RLEACCEL
except ImportError:
    raise ImportError(
        "\n<Pygame> library is missing on your system."
        "\nTry: \n   C:\\pip install pygame on a Windows command prompt."
    )


pygame.init()
pygame.font.init()

font = pygame.font.SysFont("Arial", 15)


def show_fps(screen_, fps_, avg_) -> list:
    """Display the current and average framerate in the upper-left corner."""

    fps_text = font.render(
        f"CPU fps:{fps_:.3f}",
        True,
        pygame.Color("coral"),
    )
    screen_.blit(fps_text, (10, 0))

    average = sum(avg_) / len(avg_) if avg_ else 0.0

    if average:
        average_text = font.render(
            f"avg:{average:.3f}",
            True,
            pygame.Color("coral"),
        )
        screen_.blit(average_text, (120, 0))

    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


# ---------------------------------------------------------------------------
# Display configuration
# ---------------------------------------------------------------------------

WIDTH = 800
HEIGHT = 600

SCREEN = pygame.display.set_mode(
    (WIDTH, HEIGHT),
    pygame.FULLSCREEN | pygame.SCALED,
    )

SCREEN.convert(32, RLEACCEL)
SCREEN.set_alpha(None)


# ---------------------------------------------------------------------------
# Load and prepare the background image.
# ---------------------------------------------------------------------------

try:
    BACKGROUND = pygame.image.load("../Assets/img.jpg").convert()
except FileNotFoundError:
    raise FileNotFoundError(
        "\nImage file img.jpg is missing from the Assets directory."
    )

BACKGROUND = pygame.transform.smoothscale(
    BACKGROUND,
    (WIDTH, HEIGHT),
)

pygame.display.set_caption("Cloud & smoke effect")


# ---------------------------------------------------------------------------
# Cloud simulation buffers.
# ---------------------------------------------------------------------------

CLOCK = pygame.time.Clock()
GAME = True

CLOUD_ARRAY = numpy.zeros(
    (HEIGHT, WIDTH),
    dtype=numpy.float32,
)


# ---------------------------------------------------------------------------
# Build the RGB heatmap used to colourize the cloud effect.
# ---------------------------------------------------------------------------

heatmap_rescale = numpy.zeros(
    256 * 2 * 3,
    dtype=numpy.uint32,
    )

arr1 = create_line_gradient_rgb(
    255,
    (0, 0, 0),
    (150, 150, 150),
)

arr2 = create_line_gradient_rgb(
    255,
    (255, 255, 255),
    (0, 0, 0),
)

arr3 = numpy.concatenate(
    (arr1, arr2),
    axis=None,
)

i = 0

for r in range(0, 1530, 3):
    heatmap_rescale[i] = rgb_to_int(
        arr3[r],
        arr3[r + 1],
        arr3[r + 2],
    )
    i += 1


# ---------------------------------------------------------------------------
# Main application loop.
# ---------------------------------------------------------------------------

avg = []
bpf = 0
delta = 0.1

while GAME:

    # Process Pygame events.
    for event in pygame.event.get():
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            GAME = False
            break

    # Draw the background.
    SCREEN.blit(BACKGROUND, (0, 0))

    # Generate the animated CPU cloud/smoke effect.
    surface_ = cloud_effect(
        WIDTH,
        HEIGHT,
        3.9650 + uniform(-0.012, 0.008),
        heatmap_rescale,
        CLOUD_ARRAY,
        reduce_factor_=3,
        cloud_intensity_=randint(0, 64),
        smooth_=True,
        bloom_=True,
        fast_bloom_=True,
        bpf_threshold_=bpf,
        low_=0,
        high_=WIDTH,
        brightness_=True,
        brightness_intensity_=-0.05,
        transpose_=False,
        surface_=None,
        blur_=False,
        )

    # Combine the cloud layer with the background.
    SCREEN.blit(
        surface_,
        (0, 0),
        special_flags=BLEND_RGB_MAX,
    )

    # Display FPS information.
    fps = CLOCK.get_fps()
    avg.append(fps)
    avg = show_fps(SCREEN, fps, avg)

    pygame.display.flip()
    CLOCK.tick()

    # Animate the bright-pass filter threshold between 0 and 45.
    bpf += delta
    bpf = max(0, min(bpf, 45))

    if bpf == 45 or bpf == 0:
        delta *= -1

    pygame.display.set_caption(
        "Cloud & smoke effect %.2f fps (%sx%s)"
        % (CLOCK.get_fps(), WIDTH, HEIGHT)
    )


pygame.quit()

