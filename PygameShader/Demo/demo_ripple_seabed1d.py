
"""
PygameShader RIPPLE DEMO
========================

Demonstration of a real-time 2D ripple/wave propagation algorithm
implemented with the PygameShader library.

The algorithm simulates the propagation of waves across a two-dimensional
surface using two buffers:

    * ``previous`` stores the wave state from the previous iteration.
    * ``current``  stores the newly calculated wave state.

When energy is introduced at a point on the simulated surface, the
disturbance propagates to neighboring pixels over subsequent iterations,
creating a circular wave pattern similar to ripples produced when an
object disturbs the surface of water.

In this demonstration, mouse movement acts as the source of the
disturbance. Moving the mouse continuously injects energy into the wave
field at the cursor position. The resulting wave simulation is then used
by ``ripple_seabed1d()`` to distort the background texture, producing the
visual appearance of a water ripple.

The simulation uses a pair of floating-point arrays rather than modifying
the image directly. This separation between the physical wave state and
the rendered image allows the wave equation to be evaluated independently
from the texture used for display.

The two wave buffers are exchanged after each iteration:

    previous <-> current

This double-buffering approach is important because each new wave value
must be calculated from the state of the previous iteration rather than
from values that have already been modified during the current iteration.

The ``dispersion`` parameter controls the propagation behavior of the
wave field. A larger value generally produces stronger/faster changes in
the simulated wave propagation, while a smaller value produces a more
subtle effect.

The ripple simulation is performed on the CPU and operates directly on
one-dimensional contiguous arrays. The demo therefore also illustrates
how a numerical simulation can be combined with a Pygame pixel buffer to
produce a real-time graphical effect.

Algorithm overview
------------------

    Mouse input
        |
        v
    Inject energy into ``previous``
        |
        v
    Evaluate neighboring wave values
        |
        v
    Calculate ``current`` wave state
        |
        v
    Swap ``previous`` and ``current``
        |
        v
    Use wave displacement to distort texture
        |
        v
    Write result to the Pygame display buffer

The result is a CPU-based interactive ripple effect where the user can
generate and observe wave propagation in real time.

Controls
--------

    Mouse movement
        Generate ripples at the cursor position.

    ESC
        Exit the demonstration.

This demo is intended to visualize the behavior of the ripple algorithm
rather than provide a physically accurate fluid simulation.
"""


from PygameShader.shader import ripple_seabed1d
from PygameShader.misc import _randi


try:
    import numpy
    from numpy import uint8
except ImportError:
    raise ImportError("\n<numpy> library is missing on your system."
          "\nTry: \n   C:\\pip install numpy on a window command prompt.")

# PYGAME IS REQUIRED
try:
    import pygame
    from pygame import Surface, RLEACCEL, QUIT, K_SPACE, BLEND_RGB_ADD, BLEND_RGB_MIN

except ImportError:
    raise ImportError("\n<Pygame> library is missing on your system."
          "\nTry: \n   C:\\pip install pygame on a window command prompt.")

pygame.font.init()
font = pygame.font.SysFont("Arial", 15)


def show_fps(screen_, fps_, avg_) -> list:

    """ Show framerate in upper left corner """
    fps = str(f"Move your mouse - fps:{fps_:.3f}")
    av = sum(avg_)/len(avg_) if len(avg_) > 0 else 0
    fps_text = font.render(fps, True, pygame.Color("coral"))
    screen_.blit(fps_text, (10, 0))
    if av != 0:
        av = str(f"avg:{av:.3f}")
        avg_text = font.render(av, True, pygame.Color("coral"))
        screen_.blit(avg_text, (250, 0))
    if len(avg_) > 200:
        avg_ = avg_[200:]
    return avg_

width = 800
height = 600

SCREENRECT = pygame.Rect(0, 0, width, height)
SCREEN = pygame.display.set_mode(SCREENRECT.size, pygame.SCALED, 32)
pygame.init()

clock = pygame.time.Clock()
FRAME = 0
STOP_GAME = False

try:
    texture = pygame.image.load('../Assets/background2.jpg').convert()
except FileNotFoundError:
    raise FileNotFoundError(
        '\nImage file background2.jpg is missing from the Assets directory.')

texture = pygame.transform.smoothscale(texture, (width, height))
background = texture.copy()

current = numpy.empty((width *  height), dtype=numpy.float32, order='C')
previous = numpy.empty((width * height), dtype=numpy.float32, order='C')
texture_array = numpy.ascontiguousarray(texture.get_buffer(), dtype=numpy.uint8)
back_array = SCREEN.get_buffer()

bytesize = texture.get_bytesize()

# TWEAKS
cget_fps = clock.get_fps
event_pump = pygame.event.pump
event_get = pygame.event.get
get_key = pygame.key.get_pressed
get_pos = pygame.mouse.get_pos
flip = pygame.display.flip

avg = []
STOP_GAME = True


mouse_pos = pygame.math.Vector2()
mouse_pos.x = 0
mouse_pos.y = 0

p_2_14 = 15000
p_2_10 = 1500
p_2_15 = 10000

avg = []

while STOP_GAME:

    pygame.display.set_caption(
        "DEMO ripple effect CPU : FPS %s " % round(cget_fps(), 2))

    event_pump()

    keys = get_key()
    for event in event_get():

        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

        if event.type == pygame.MOUSEMOTION:
            x, y = pygame.mouse.get_pos()
            index = y * width + x
            previous[index] = p_2_14

    if _randi(0, 1000) > 980:
        x = _randi(0, width - 2)
        y = _randi(0, height - 2)
        index = y * width + x
        #previous[index] = _randi(p_2_10, p_2_15)

    previous, current, back_array = \
        ripple_seabed1d(
            width,
            height,
            previous,
            current,
            texture_array,
            back_array,
            bytesize,
            dispersion=0.009
        )

    clock.tick()
    t = clock.get_fps()
    avg.append(t)
    FRAME += 1

    flip()

    pygame.display.set_caption(
        "Test ripple effect %s fps  "
        "(%sx%s)" % (round(sum(avg) / len(avg), 2), width, height))

    avg = avg[-100:]

pygame.quit()