""""
TEST LIBRARY shader
"""


import math
import sys
import unittest
import os
import time
from random import uniform, randint, random
from os import path

import PygameShader
from PygameShader.BurstSurface import burst_surface
from PygameShader.PygameTools import *
from PygameShader import *
from PygameShader.misc import *
from PygameShader.gaussianBlur5x5 import *
from PygameShader.RGBConvert import *

import math

import numpy
from numpy import uint8, asarray
import pygame
from pygame.freetype import STYLE_NORMAL
from pygame.surfarray import make_surface, pixels3d, array3d
from pygame.transform import scale, smoothscale
from pygame.image import tostring
from pygame import BLEND_RGB_ADD, RLEACCEL, BLEND_RGB_MAX, BLEND_RGB_MIN, BLEND_RGB_SUB, \
    BLEND_RGB_MULT, freetype
import os

_CUPY = True
try:
    import cupy
except ImportError:
    _CUPY = False

if _CUPY:
    try:
        from PygameShader.shader_gpu import *
    except:
        _CUPY = False

os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"

# PROJECT_PATH = list(PygameShader.__path__)
# os.chdir(PROJECT_PATH[0] + "/tests")
#
# print(PROJECT_PATH, PROJECT_PATH[0])

WIDTH = 800
HEIGHT = 600
SCREEN = pygame.display.set_mode((WIDTH, HEIGHT), pygame.SCALED)

shader_list = \
    {
        "bgr": "RGB to BGR",
        "brg": "RGB to BRG",
        "grey": "grayscale Luminosity",
        "sepia": "Sepia",
        "median": "Median",
        "median_grayscale": "Median grayscale",
        "color_reduction": "Color reduction",
        "sobel": "Sobel",
        "sobel_fast": "Sobel fast_",
        "invert": "Invert",
        "blur": "Blur",
        "wave": "Wave",
        "swirl": "Swirl",
        "plasma_config": "Plasma",
        "brightness": "Brightness",
        "saturation": "Saturation",
        "bpf": "Bright pass filter",
        "bloom": "Bloom",
        "fisheye": "Fisheye",
        "tv_scan": "TV",
        "heatmap": "Heatmap",
        "predator_vision": "Predator Vision",
        "blood": "Blood",
        "sharpen": "Sharpen",
        "fire_effect": "Fire Effect 1",
        "dampening": "Dampening",
        "lateral_dampening": "Lateral dampening",
        "mirroring": "Mirror image",
        "cloud_effect": "Shader cloud",
        "tunnel_render32": "Tunnel",
        "ripple": "Water Ripple",
        "heatconvection": "Heatwave",
        "horizontal_glitch": "Horizontal glitch",
        "plasma": "Plasma 2"
    }


def display_shader(shader_name: str, timer=5, flag=0, *args, **kwargs):
    background = pygame.image.load("../Assets/background.jpg").convert()
    background = pygame.transform.smoothscale(background, (WIDTH, HEIGHT))
    background.convert(32, RLEACCEL)
    image = background.copy()

    all_shaders = shader_list.keys()
    if shader_name not in all_shaders:
        raise ValueError("\nShader name is invalid got %s" % shader_name)

    try:
        pygame.display.set_caption("Testing %s" % shader_list[shader_name])

    except IndexError:
        raise IndexError('\nShader name is incorrect got %s' % shader_name)

    shader_ = shader_list[shader_name]

    frame = 0
    clock = pygame.time.Clock()
    game = True

    t = time.time()

    options = " "
    for opt in args:
        options += ", " + str(opt)

    hsl_rotation = False
    hsl_value = 0.0
    if shader_name in ("hsl_effect",
                       "hsl_fast"):
        hsl_rotation = True

        hsl_value = 0.0

    angle = 0

    while game:

        if hsl_rotation:

            exec(str(shader_name) + "(image, hsl_value)")
        else:
            exec(str(shader_name) + "(image)"
                 if kwargs is None else str(shader_name) + "(image" + options + ")")

        pygame.event.pump()
        for _ in pygame.event.get():

            keys = pygame.key.get_pressed()

            if keys[pygame.K_ESCAPE]:
                game = False

        SCREEN.blit(image, (0, 0), special_flags=flag)
        pygame.display.flip()
        clock.tick()
        frame += 1
        v = 0
        pygame.display.set_caption(
            "Testing %s @ %s fps (%sx%s) " %
            (shader_, round(clock.get_fps(), 2), WIDTH, HEIGHT))
        image = background.copy()

        if hsl_rotation:

            if hsl_value > 1.0:
                v *= -1
            elif hsl_value < -1.0:
                v *= -1

            hsl_value += v

            if hsl_value > 1.0:
                hsl_value = 1.0

            elif hsl_value < -1.0:
                hsl_value = -1.0

        if time.time() - t > timer:
            break

        angle += 0.01
        angle %= 1


class ShaderRgbToBgrInplace(unittest.TestCase):
    """
    Test the bgr_copy function using a Pygame display.
    """

    def test_bgr_copy(self) -> None:
        """
        Display the BGR-converted image for five seconds.
        The user can exit early by pressing ESC or closing the window.
        """

        # Define the display dimensions and demonstration duration.
        width = 800
        height = 800
        duration = 5.0

        # Create a clock to measure and limit the frame rate.
        clock = pygame.time.Clock()

        # Initialize the main loop state and record the start time.
        frame = 0
        running = True
        start_time = time.perf_counter()

        try:
            # Load the background image and convert it to the display format.
            # This conversion improves blitting performance.
            background = pygame.image.load(
                "../Assets/background.jpg"
            ).convert()

            # Resize the image to match the intended display dimensions.
            background = pygame.transform.smoothscale(
                background, (width, height)
            )

            # Run the demonstration until the timeout or a user exit request.
            while running:

                # Process window events, including the close button and ESC.
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif (
                            event.type == pygame.KEYDOWN
                            and event.key == pygame.K_ESCAPE
                    ):
                        running = False

                # Stop processing frames if an exit request was received.
                if not running:
                    break

                # Convert the background image from RGB to BGR.
                # The returned surface is used for rendering.
                image = bgr_copy(background)

                # Draw the converted image and present the completed frame.
                SCREEN.blit(image, (0, 0))
                pygame.display.flip()

                # Increment the frame counter and update the frame-rate data.
                frame += 1
                clock.tick()

                # Display the current FPS and image dimensions in the title bar.
                pygame.display.set_caption(
                    "Test bgr_copy | %.2f FPS | %dx%d"
                    % (clock.get_fps(), width, height)
                )

                # End the demonstration when the specified duration has elapsed.
                if time.perf_counter() - start_time >= duration:
                    break

        finally:
            # Restore the default window caption, even if an exception occurs.
            pygame.display.set_caption("Pygame")


class TestShaderRgbToBrgInplace(unittest.TestCase):
    """
    Test the brg function using a Pygame display.

    Load and resize a background image, then apply the brg shader
    in place on each frame. Display the modified image for five seconds,
    allowing the user to exit early by pressing ESC.

    A copy of the original surface is retained and restored after
    each frame so that the color transformation does not accumulate
    across successive iterations.

    The window caption displays the current frame rate and image
    dimensions. The test uses the existing SCREEN display surface.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the interactive BRG shader demonstration.

        Initialize the background image, preserve its original pixel data,
        and repeatedly apply the in-place brg transformation. Render the
        result until five seconds have elapsed or ESC is pressed.

        :return: None
        """

        BCK1 = pygame.image.load("../Assets/background.jpg").convert()
        BCK1 = pygame.transform.smoothscale(BCK1, (WIDTH, HEIGHT))
        bck_cp = BCK1.copy()
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        t = time.time()
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            brg(BCK1)
            # SCREEN.fill((0, 10, 5))
            SCREEN.blit(BCK1, (0, 0))
            pygame.display.flip()

            BCK1 = bck_cp.copy()

            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test brg %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))
            if time.time() - t > 5:
                break


class TestShaderGreyscaleLuminosity24Inplace(unittest.TestCase):
    """
    Test the grey_copy function using a Pygame display.

    Load a background image, resize it to the target display dimensions,
    and apply the 24-bit greyscale luminosity transformation. Display the
    resulting image for five seconds, allowing the user to exit early
    by pressing ESC.

    The grey_copy function is expected to produce a greyscale image
    based on pixel luminosity while preserving the original background
    image if the operation is not performed in place.

    The display is refreshed on each frame, and the window caption
    reports the current frame rate and image dimensions.

    The test uses the existing SCREEN display surface.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the interactive 24-bit greyscale luminosity demonstration.

        Initialize the background image and clock, then repeatedly
        transform the image using grey_copy and render the result.
        Continue until five seconds have elapsed or ESC is pressed.

        :return: None
        """
        WIDTH = 800
        HEIGHT = 800

        BCK1 = pygame.image.load("../Assets/background.jpg")  # .convert_alpha()
        BCK1 = pygame.transform.smoothscale(BCK1, (WIDTH, HEIGHT))

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        t = time.time()
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            im = grey_copy(BCK1)  # .convert_alpha()
            SCREEN.fill((0, 10, 5))
            SCREEN.blit(im, (0, 0))
            pygame.display.flip()

            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test grey_copy %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))
            if time.time() - t > 5:
                break


class TestShaderSepia24Inplace(unittest.TestCase):
    """
    Test the sepia_copy function using a Pygame display.

    Load a background image, resize it to 800 x 800 pixels, and apply
    a 24-bit sepia color transformation. Display the processed image
    for up to 50 seconds, allowing the user to exit early by pressing ESC.

    The sepia_copy function is expected to return a sepia-toned image
    without modifying the original background surface.

    The display is refreshed on each frame, and the window caption
    reports the current frame rate and image dimensions.

    The test uses the existing SCREEN display surface.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the interactive 24-bit sepia shader demonstration.

        Initialize the background image and clock, repeatedly apply
        sepia_copy, and render the resulting image. Continue until
        50 seconds have elapsed or ESC is pressed.

        :return: None
        """
        WIDTH = 800
        HEIGHT = 800

        BCK1 = pygame.image.load("../Assets/background.jpg")  # .convert_alpha()
        BCK1 = pygame.transform.smoothscale(BCK1, (WIDTH, HEIGHT))

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        t = time.time()
        while GAME:

            # Process window events and check whether ESC was pressed.
            # pygame.event.get() retrieves and removes pending events.
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the sepia transformation and retrieve the resulting image.
            im = sepia_copy(BCK1)  # .convert_alpha()

            # Clear the display, draw the processed image, and present the frame.
            SCREEN.fill((0, 10, 5))
            SCREEN.blit(im, (0, 0))
            pygame.display.flip()

            # Update the frame-rate measurement and frame counter.
            CLOCK.tick()
            FRAME += 1

            # Display the current FPS and image dimensions in the window title.
            pygame.display.set_caption(
                "Test SEPIA %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            # Stop the demonstration after 50 seconds.
            if time.time() - t > 50:
                break

        # Alternative shared demonstration interface:
        # display_shader("sepia", timer=5, flag=0)


class TestShaderMedianFilter24Inplace(unittest.TestCase):
    """
    Test the median filter using the shared shader demonstration interface.

    Invoke display_shader to apply the median filter to an image and
    display the result for five seconds. The demonstration is selected
    by the "median" shader identifier.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Launch the median filter demonstration for five seconds.

        :return: None
        """
        # Select the median filter and use the default display settings.
        display_shader("median", timer=5, flag=0)


class TestShaderMedianGrayscaleFilter24Inplace(unittest.TestCase):
    """
    Test the greyscale median filter using the shared shader interface.

    Invoke display_shader to apply the median_grayscale filter and
    display the result for five seconds.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Launch the greyscale median filter demonstration for five seconds.

        :return: None
        """
        # Select the greyscale median filter.
        display_shader("median_grayscale", timer=5, flag=0)


#
# class TestShaderMedianFilter24AvgInplace(unittest.TestCase):
#     """
#     Test the average median filter using the shared shader interface.
#
#     This disabled test would invoke display_shader with the "median_avg"
#     shader identifier and display the result for five seconds.
#
#     :return: None
#     """
#
#     # pylint: disable=too-many-statements
#     @staticmethod
#     def runTest() -> None:
#         """
#         Launch the average median filter demonstration.
#
#         :return: None
#         """
#         display_shader("median_avg", timer=5, flag=0)


class TestShaderColorReduction24Inplace(unittest.TestCase):
    """
    Test the color reduction (posterization) shader using a Pygame display.

    Load a background image, convert it to the display format, and resize
    it to the configured WIDTH and HEIGHT dimensions. Preserve a copy
    of the original image and repeatedly apply posterize with different
    color_number values.

    Cycle through the configured color reduction levels every 250 frames.
    Display the processed image and report the current frame rate,
    dimensions, and calculated color count in the window caption.

    The demonstration runs for up to ten seconds and can be terminated
    early by pressing ESC.

    The test uses the existing SCREEN display surface and the WIDTH
    and HEIGHT variables defined by the surrounding test module.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the interactive color reduction demonstration.

        Initialize the background image, frame-rate clock, and list of
        color reduction levels. Repeatedly apply posterize, render the
        result, and advance to the next level every 250 frames.

        :return: None
        """
        # Load the background image and convert it to the display format.
        background = pygame.image.load("../Assets/background.jpg").convert()

        # Resize the image to the dimensions configured by the test module.
        background = pygame.transform.smoothscale(background, (WIDTH, HEIGHT))

        # Preserve a separate surface for the posterization operation.
        bck_copy = background.copy()

        # Set the initial window title.
        pygame.display.set_caption("Test color_reduction")

        # Initialize the frame counter, clock, and main loop state.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        # Define the posterization levels to cycle through.
        COLORS = [64, 32, 24, 16, 8, 4, 2]
        INDEX = 0

        # Record the start time for the ten-second timeout.
        t = time.time()
        while GAME:

            # Process pending events and check whether ESC was pressed.
            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False

            # Apply posterization using the current color reduction level.
            # This operation modifies bck_copy if posterize works in place.
            posterize(bck_copy, color_number=COLORS[INDEX])

            # Draw the processed surface and present the frame.
            # SCREEN.fill((0, 0, 0))
            SCREEN.blit(bck_copy, (0, 0))
            pygame.display.flip()

            # Update the frame-rate measurement and total frame count.
            CLOCK.tick()
            FRAME += 1

            # Update the title with FPS, dimensions, and the calculated
            # color count associated with the current reduction level.
            pygame.display.set_caption(
                "Test color_reduction %s fps "
                "(%sx%s) %s colors" % (
                    round(CLOCK.get_fps(), 2),
                    WIDTH,
                    HEIGHT,
                    COLORS[INDEX] ** 2 * 2
                )
            )

            # Advance to the next reduction level every 250 frames.
            if FRAME % 250 == 0:
                INDEX += 1

                # Restart the sequence after the final reduction level.
                if INDEX >= len(COLORS):
                    INDEX = 0

            # Restore the original image before the next iteration if needed.
            # bck_copy = bck_copy.copy()

            # Stop the demonstration after ten seconds.
            if time.time() - t > 10:
                break


class TestShaderSobel24Inplace(unittest.TestCase):
    """
    Test the Sobel edge detection shader using the shared display interface.

    Invoke display_shader with the "sobel" shader identifier to display
    the result of Sobel edge detection. The display duration and other
    settings are determined by the helper function's default arguments.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Launch the Sobel edge detection demonstration.

        :return: None
        """
        # Select the standard Sobel edge detection shader.
        display_shader("sobel")


class TestShaderSobel24FastInplace(unittest.TestCase):
    """
    Test the fast Sobel edge detection shader.

    Invoke display_shader with the "sobel_fast" shader identifier and
    display the result for five seconds using the specified display flag.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Launch the fast Sobel edge detection demonstration for five seconds.

        :return: None
        """
        # Select the optimized Sobel shader and configure the display duration.
        display_shader("sobel_fast", timer=5, flag=0)


class TestShaderInvertSurface24bitInplace(unittest.TestCase):
    """
    Test the invert_copy function using a Pygame display.

    Load a background image, resize it to 800 x 800 pixels, and apply
    the color inversion transformation on each frame. Display the
    processed image for five seconds, allowing the user to exit early
    by pressing ESC.

    The invert_copy function is expected to return the inverted image.
    The original background surface is retained as the input for each
    iteration, preventing successive transformations from accumulating.

    The display is refreshed on each frame, and the window caption
    reports the current frame rate and image dimensions.

    The test uses the existing SCREEN display surface.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the interactive 24-bit surface inversion demonstration.

        Initialize the background image and clock, repeatedly apply
        invert_copy, and render the resulting image. Continue until
        five seconds have elapsed or ESC is pressed.

        :return: None
        """
        # Define the image dimensions.
        WIDTH = 800
        HEIGHT = 800

        # Load the background image and resize it to the target dimensions.
        BCK1 = pygame.image.load("../Assets/background.jpg")
        BCK1 = pygame.transform.smoothscale(BCK1, (WIDTH, HEIGHT))

        # Initialize the frame counter, clock, and loop state.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        # Record the start time to enforce the demonstration timeout.
        t = time.time()
        while GAME:

            # Process pending events and check for an ESC key press.
            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Generate the color-inverted image from the original surface.
            im = invert_copy(BCK1)

            # Draw the processed image and update the display.
            # SCREEN.fill((0, 10, 5))
            SCREEN.blit(im, (0, 0))
            pygame.display.flip()

            # Update the frame-rate measurement and frame counter.
            CLOCK.tick()
            FRAME += 1

            # Display the current FPS and image dimensions in the window title.
            pygame.display.set_caption(
                "Test invert_copy %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            # Stop the demonstration after five seconds.
            if time.time() - t > 5:
                break


class TestShaderBlur5x5Array24Inplace(unittest.TestCase):
    """
    Test the 5 x 5 blur shader using the shared display interface.

    Invoke display_shader with the "blur" shader identifier to display
    the blurred image. The demonstration duration and other settings
    are determined by the helper function's default arguments.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Launch the 5 x 5 blur shader demonstration.

        :return: None
        """
        # Select the blur shader.
        display_shader("blur")


class TestShaderWave24bitInplace(unittest.TestCase):
    """
    Test the wave32 image distortion effect using a Pygame display.

    Load an image with an alpha channel, resize it to the configured
    WIDTH and HEIGHT dimensions, and preserve a copy of the background.
    Apply a wave distortion whose angle increases by five degrees per
    frame, cycling through a complete 360-degree rotation.

    Render each transformed frame over a dark red background. Display
    the current frame rate and image dimensions in the window caption.

    The demonstration runs for up to five seconds and can be terminated
    early by pressing ESC.

    The test uses the existing SCREEN display surface and the WIDTH
    and HEIGHT variables defined by the surrounding test module.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the interactive wave distortion demonstration.

        Initialize the background image and clock, repeatedly apply
        wave32 using the current angle, and render the distorted image.
        Restore the original image after each frame and advance the
        wave angle by five degrees.

        :return: None
        """
        # Load the source image while preserving its alpha channel.
        background = pygame.image.load("../Assets/px.png").convert_alpha()

        # Resize the source image to the configured display dimensions.
        background = pygame.transform.smoothscale(
            background, (WIDTH, HEIGHT)
        )

        # Request a 32-bit conversion.
        # Note: convert(32) returns a new surface, so retain its result
        # if this conversion is required for the wave32 implementation.
        background.convert(32)

        # Create the working surface used by the wave effect.
        image = background.copy()

        # Set the initial window caption.
        pygame.display.set_caption("Test wave")

        # Initialize the frame counter, clock, and main loop state.
        frame = 0
        clock = pygame.time.Clock()
        game = True

        # Initialize the wave angle in degrees.
        angle = 0

        # Record the start time for the five-second timeout.
        t = time.time()
        while game:

            # Clear the display with a dark red background.
            SCREEN.fill((50, 0, 0))

            # Apply the wave distortion using the angle in radians.
            # The amplitude or strength parameter is set to 10.
            wave32(image, angle * math.pi / 180, 10)

            # Process pending events and check whether ESC was pressed.
            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    game = False

            # Draw the distorted image and present the frame.
            SCREEN.blit(image, (0, 0))
            pygame.display.flip()

            # Update the frame-rate measurement and frame counter.
            clock.tick()
            frame += 1

            # Display the current FPS and image dimensions in the window title.
            pygame.display.set_caption(
                "Test wave %s fps "
                "(%sx%s)" % (round(clock.get_fps(), 2), WIDTH, HEIGHT))

            # Restore the original pixels before the next transformation.
            image = background.copy()

            # Advance the angle by five degrees and wrap it to 0-359.
            angle += 5
            angle %= 360

            # Stop the demonstration after five seconds.
            if time.time() - t > 5:
                break


class TestShaderPlasmaInplace(unittest.TestCase):
    """
    Test the plasma shader using a Pygame display.

    Load and resize a background image, construct a custom heatmap from
    a sequence of RGB color ranges, and convert the heatmap into packed
    integer RGB values. Reverse the resulting heatmap array to control
    the order in which its colors are applied.

    On each frame, copy the background, apply the plasma effect using
    an incrementing frame parameter, and add the original background
    using additive RGB blending. Display the result for five seconds,
    allowing the user to exit early by pressing ESC.

    The window caption reports the current frame rate and image dimensions.
    The test uses the existing SCREEN display surface and the WIDTH
    and HEIGHT variables defined by the surrounding test module.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the interactive plasma shader demonstration.

        Generate the heatmap lookup table, initialize the background
        image and clock, and repeatedly render the animated plasma
        effect until five seconds have elapsed or ESC is pressed.

        :return: None
        """
        # Load the background image and convert it to the display format.
        background = pygame.image.load("../Assets/background.jpg").convert()

        # Resize the background to the configured display dimensions.
        background = pygame.transform.smoothscale(background, (WIDTH, HEIGHT))

        # Request a 32-bit conversion.
        # Note: convert(32) returns a new surface and does not modify
        # the original background unless its result is assigned.
        background.convert(32)

        # Preserve the original image for each frame of the animation.
        image = background.copy()

        # Set the initial window caption.
        pygame.display.set_caption("Test plasma")

        # Initialize the animation parameter, clock, and loop state.
        FRAME = 0.0
        CLOCK = pygame.time.Clock()
        GAME = True

        # Define wavelength ranges used to construct the custom heatmap.
        # Each pair represents the lower and upper bounds of a color range.
        arr = numpy.array([
            0, 1,  # Violet
            0, 1,  # Blue
            0, 1,  # Green
            2, 619,  # Yellow
            620, 650,  # Orange
            651, 660  # Red
        ], numpy.int32)

        # Generate the heatmap entries for the range 380 through 799.
        # The input to custom_map is offset by 20.
        HEATMAP = [custom_map(i - 20, arr, 1.0) for i in range(380, 800)]

        # Allocate a three-channel array to store the generated RGB colors.
        heatmap_array = numpy.zeros((800 - 380, 3), uint8)

        # Allocate a lookup table of 255 packed 32-bit RGB values.
        heatmap_rescale = numpy.zeros(255, numpy.uint32)

        # Copy the generated RGB components into the heatmap array.
        i = 0
        for t in HEATMAP:
            heatmap_array[i, 0] = t[0]
            heatmap_array[i, 1] = t[1]
            heatmap_array[i, 2] = t[2]
            i += 1

        # Resample the heatmap to 255 entries and pack each RGB color
        # into an integer representation using rgb_to_int.
        for r in range(0, 255):
            s = int(r * (800.0 - 380.0) / 255)
            heatmap_rescale[r] = rgb_to_int(
                heatmap_array[s][0],
                heatmap_array[s][1],
                heatmap_array[s][2]
            )

        # Reverse the lookup table and ensure its memory is contiguous.
        heatmap_rescale = numpy.ascontiguousarray(heatmap_rescale[::-1])

        # Record the start time for the five-second timeout.
        t = time.time()
        while GAME:

            # Process pending events and check whether ESC was pressed.
            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False

            # Start from a fresh copy of the original image and apply plasma.
            im = image.copy()
            plasma(im, FRAME, heatmap_rescale)

            # Add the original background to the plasma image using
            # additive RGB blending.
            im.blit(image, (0, 0), special_flags=BLEND_RGB_ADD)

            # Draw the composited image and present the completed frame.
            SCREEN.blit(im, (0, 0))
            pygame.display.flip()

            # Update the frame-rate measurement and animation parameter.
            CLOCK.tick()
            FRAME += 0.2

            # Display the current FPS and image dimensions in the window title.
            pygame.display.set_caption(
                "Test plasma %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            # Stop the demonstration after five seconds.
            if time.time() - t > 5:
                break


class TestShaderPlasma24bitInplace(unittest.TestCase):
    """
    Test the configurable plasma shader using a Pygame display.

    Load and resize a background image, then apply the plasma_config
    effect with fixed saturation and value parameters. The animation
    parameter increases on each frame to produce a changing plasma
    pattern.

    Display the processed image for up to fifteen seconds, allowing
    the user to exit early by pressing ESC. The window caption reports
    the current frame rate and image dimensions.

    The test uses the existing SCREEN display surface and the WIDTH
    and HEIGHT variables defined by the surrounding test module.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the configurable plasma shader demonstration.

        Initialize the background image and clock, repeatedly apply
        plasma_config with fixed saturation and value settings, and
        render each frame. Restore the original background before
        the next iteration.

        :return: None
        """
        # Load the background image and convert it to the display format.
        background = pygame.image.load("../Assets/background.jpg").convert()

        # Resize the image to the configured display dimensions.
        background = pygame.transform.smoothscale(background, (WIDTH, HEIGHT))

        # Request a 32-bit conversion.
        # The returned surface is not used here; assign it if required.
        background.convert(32)

        # Create the working surface for the plasma effect.
        image = background.copy()

        # Set the initial window caption.
        pygame.display.set_caption("Test plasma_config")

        # Initialize the animation parameter, clock, and loop state.
        FRAME = 0.0
        CLOCK = pygame.time.Clock()
        GAME = True

        # Record the start time for the fifteen-second timeout.
        t = time.time()
        while GAME:

            # Apply the configurable plasma effect.
            # Saturation and value remain constant throughout the animation.
            plasma_config(image, FRAME, sat_=0.12, value_=0.38)

            # Process pending events and check whether ESC was pressed.
            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False

            # Draw the processed image and present the frame.
            # SCREEN.fill((0, 0, 0))
            SCREEN.blit(image, (0, 0))
            pygame.display.flip()

            # Update the frame-rate measurement and animation parameter.
            CLOCK.tick()
            FRAME += 0.2

            # Display the current FPS and image dimensions in the window title.
            pygame.display.set_caption(
                "Test plasma_config %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            # Restore the original pixels before the next iteration.
            image = background.copy()

            # Stop the demonstration after fifteen seconds.
            if time.time() - t > 15:
                break


class TestShaderBrightness24Inplace(unittest.TestCase):
    """
    Test the brightness shader using a Pygame display.

    Load and resize a background image, then animate the brightness
    parameter between -1.0 and 1.0. The brightness function is applied
    to a working copy of the background on each frame so that changes
    do not accumulate between iterations.

    Display the processed image for up to twenty seconds, allowing
    the user to exit early by pressing ESC. The window caption reports
    the current frame rate and image dimensions.

    The test uses the existing SCREEN display surface and the WIDTH
    and HEIGHT variables defined by the surrounding test module.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the interactive brightness demonstration.

        Initialize the background image and clock, repeatedly apply
        brightness with an oscillating parameter, and render the result.
        Reverse the direction of the parameter at its upper and lower
        limits to create a continuous brightness animation.

        :return: None
        """
        # Load the source image and convert it to the display format.
        background = pygame.image.load("../Assets/aliens.jpg").convert()

        # Resize the background to the configured display dimensions.
        background = pygame.transform.smoothscale(background, (WIDTH, HEIGHT))

        # Create the working image used by the brightness shader.
        image = background.copy()

        # Set the initial window caption.
        pygame.display.set_caption("Test brightness")

        # Initialize the frame counter, clock, and main loop state.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        # Define the brightness step and initial brightness value.
        V = 0.01
        BRIGHT = 0.0

        # Record the start time for the twenty-second timeout.
        t = time.time()
        while GAME:

            # Process pending events and check whether ESC was pressed.
            # pygame.event.pump() is unnecessary because pygame.event.get()
            # also processes the event queue.
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the current brightness adjustment to the working image.
            brightness(image, BRIGHT)

            # Draw the processed image and present the completed frame.
            # SCREEN.fill((0, 0, 0))
            SCREEN.blit(image, (0, 0))
            pygame.display.flip()

            # Update the frame-rate measurement and frame counter.
            CLOCK.tick()
            FRAME += 1

            # Display the current FPS and image dimensions in the window title.
            pygame.display.set_caption(
                "Test brightness %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            # Restore the original pixels before the next iteration.
            image = background.copy()

            # Reverse the brightness direction at the upper or lower limit.
            if BRIGHT >= 1.0:
                V *= -1
                BRIGHT = 1.0
            elif BRIGHT <= -1.0:
                V *= -1
                BRIGHT = -1

            # Advance the brightness parameter.
            BRIGHT += V

            # Stop the demonstration after twenty seconds.
            if time.time() - t > 20:
                break


class TestShaderBrightness3d(unittest.TestCase):
    """
    Test the brightness3d shader using a Pygame display and a 3D pixel view.

    Load and resize a background image, then expose its RGB pixels through
    pixels3d and apply the brightness3d function with an oscillating
    brightness parameter between -1.0 and 1.0.

    The pixel view uses Pygame's surface-array interface, which locks
    the surface while the view exists. The view should not remain active
    when the surface is blitted or otherwise accessed by Pygame.

    Display the processed image for up to twenty seconds, allowing
    the user to exit early by pressing ESC. The window caption reports
    the current frame rate and image dimensions.

    The test uses the existing SCREEN display surface and the WIDTH
    and HEIGHT variables defined by the surrounding test module.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the interactive three-dimensional brightness demonstration.

        Initialize the background image and clock, apply brightness3d
        through a temporary pixels3d view, and render each result.
        Restore the original background before the next iteration.
        Reverse the brightness direction at the parameter limits.

        :return: None
        """
        # Load the source image and convert it to the display format.
        background = pygame.image.load("../Assets/aliens.jpg").convert()

        # Resize the background to the configured display dimensions.
        background = pygame.transform.smoothscale(background, (WIDTH, HEIGHT))

        # Create the working image used by the brightness shader.
        image = background.copy()

        # Set the initial window caption.
        pygame.display.set_caption("Test brightness3d")

        # Initialize the frame counter, clock, and main loop state.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        # Define the brightness step and initial brightness value.
        V = 0.01
        BRIGHT = 0.0

        # Record the start time for the twenty-second timeout.
        t = time.time()
        while GAME:

            # Process pending events and check whether ESC was pressed.
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Obtain a direct RGB pixel view and apply the brightness effect.
            # Delete the view immediately so the surface is unlocked before
            # it is rendered or accessed by other Pygame operations.
            pixel_view = pixels3d(image)
            try:
                brightness3d(pixel_view, BRIGHT)
            finally:
                del pixel_view

            # Draw the processed image and present the completed frame.
            # SCREEN.fill((0, 0, 0))
            SCREEN.blit(image, (0, 0))
            pygame.display.flip()

            # Update the frame-rate measurement and frame counter.
            CLOCK.tick()
            FRAME += 1

            # Display the current FPS and image dimensions in the window title.
            pygame.display.set_caption(
                "Test brightness3d %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            # Restore the original pixels before the next iteration.
            image = background.copy()

            # Reverse the brightness direction at the upper or lower limit.
            if BRIGHT >= 1.0:
                V *= -1
                BRIGHT = 1.0
            elif BRIGHT <= -1.0:
                V *= -1
                BRIGHT = -1

            # Advance the brightness parameter.
            BRIGHT += V

            # Stop the demonstration after twenty seconds.
            if time.time() - t > 20:
                break


class TestShaderSaturationArray24Inplace(unittest.TestCase):
    """
    Test the saturation shader using a Pygame display.

    Load and resize a background image, then animate the saturation
    parameter between -1.0 and 1.0. Apply saturation to a working copy
    of the original image on each frame so that the adjustments do not
    accumulate between iterations.

    Display the processed image for up to ten seconds, allowing the
    user to exit early by pressing ESC. The window caption reports
    the current frame rate and image dimensions.

    The test uses the existing SCREEN display surface and the WIDTH
    and HEIGHT variables defined by the surrounding test module.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the interactive saturation demonstration.

        Initialize the background image and clock, repeatedly apply
        saturation with an oscillating parameter, and render the result.
        Reverse the direction of the parameter at its upper and lower
        limits to produce a continuous saturation animation.

        :return: None
        """
        # Load the background image and convert it to the display format.
        background = pygame.image.load("../Assets/background.jpg").convert()

        # Resize the background to the configured display dimensions.
        background = pygame.transform.smoothscale(background, (WIDTH, HEIGHT))

        # Create the working image used by the saturation shader.
        image = background.copy()

        # Set the initial window caption.
        pygame.display.set_caption("Test saturation")

        # Initialize the frame counter, clock, and main loop state.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        # Define the saturation step and initial saturation value.
        V = 0.01
        SATURATION = 0.0

        # Record the start time for the ten-second timeout.
        t = time.time()
        while GAME:

            # Process pending events and check whether ESC was pressed.
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the current saturation adjustment to the working image.
            saturation(image, SATURATION)

            # Draw the processed image and present the completed frame.
            # SCREEN.fill((0, 0, 0))
            SCREEN.blit(image, (0, 0))
            pygame.display.flip()

            # Update the frame-rate measurement and frame counter.
            CLOCK.tick()
            FRAME += 1

            # Display the current FPS and image dimensions in the window title.
            pygame.display.set_caption(
                "Test saturation %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            # Restore the original pixels before the next iteration.
            image = background.copy()

            # Reverse the saturation direction at the upper or lower limit.
            if SATURATION >= 1.0:
                V *= -1
                SATURATION = 1.0
            elif SATURATION <= -1.0:
                V *= -1
                SATURATION = -1

            # Advance the saturation parameter.
            SATURATION += V

            # Stop the demonstration after ten seconds.
            if time.time() - t > 10:
                break


class TestShaderSaturation3d(unittest.TestCase):
    """
    Test the saturation3d shader using a Pygame display.

    Load and resize a background image, then animate the saturation
    parameter between -1.0 and 1.0. Apply saturation3d to the RGB pixel
    array obtained from the working surface using pixels3d.

    The saturation value changes direction at its upper and lower limits,
    producing a continuous saturation animation. Restore the original
    background after each frame to prevent successive adjustments from
    accumulating.

    Display the result for up to ten seconds, allowing the user to exit
    early by pressing ESC. The window caption reports the current frame
    rate and image dimensions.

    The test uses the existing SCREEN display surface and the WIDTH
    and HEIGHT variables defined by the surrounding test module.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the interactive three-dimensional saturation demonstration.

        Initialize the background image and clock, apply saturation3d
        through a Pygame RGB pixel view, and render the resulting image.
        Oscillate the saturation parameter between -1.0 and 1.0 until
        ten seconds have elapsed or ESC is pressed.

        :return: None
        """
        background = pygame.image.load("../Assets/background.jpg").convert()
        background = pygame.transform.smoothscale(background, (WIDTH, HEIGHT))

        image = background.copy()

        pygame.display.set_caption("Test saturation3d")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        V = 0.01
        SATURATION = 0.0
        t = time.time()
        while GAME:

            # pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            saturation3d(pixels3d(image), SATURATION)
            # SCREEN.fill((0, 0, 0))
            SCREEN.blit(image, (0, 0))
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test saturation3d %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))
            image = background.copy()
            if SATURATION >= 1.0:
                V *= -1
                SATURATION = 1.0
            elif SATURATION <= -1.0:
                V *= -1
                SATURATION = -1

            SATURATION += V
            if time.time() - t > 10:
                break


class TestShaderBpf24Inplace(unittest.TestCase):
    """
    Test the BPF shader using a Pygame display.

    Load and resize a background image, then apply the bpf effect with
    a parameter that oscillates between 0.0 and 255.0. Restore the
    background pixels after each frame so that successive transformations
    operate on the original image rather than accumulating.

    Display the processed image for up to five seconds, allowing the user
    to exit early by pressing ESC. The window caption reports the current
    frame rate and image dimensions.

    The test uses the existing SCREEN display surface and the WIDTH
    and HEIGHT variables defined by the surrounding test module.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the interactive BPF shader demonstration.

        Initialize the background image and clock, apply bpf with an
        increasing and decreasing parameter, and render each frame.
        Reverse the parameter direction at the limits of its range.

        :return: None
        """
        background = pygame.image.load("../Assets/background.jpg").convert()
        background = pygame.transform.smoothscale(background, (WIDTH, HEIGHT))
        image = background.copy()

        pygame.display.set_caption("Test bpf")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        V = 0.1
        BPF = 0.0
        t = time.time()
        while GAME:

            # pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            bpf(image, BPF)

            # SCREEN.fill((0, 0, 0))

            SCREEN.blit(image, (0, 0))
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test bpf %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            image.blit(background, (0, 0))
            # image = background.copy()

            if BPF >= 255.0:
                V *= -1
                BPF = 255.0
            elif BPF <= 0.0:
                V *= -1
                BPF = 0

            BPF += V
            if time.time() - t > 5:
                break


class TestShaderBloomEffectArray24(unittest.TestCase):
    """
    Test the bloom shader using a Pygame display.

    Load and resize a city image, then display it as the base image.
    Apply the bloom effect directly to SCREEN using the current BPF
    parameter and the fast processing option.

    The BPF parameter oscillates between 0.0 and 255.0, controlling
    the effect throughout the demonstration. The window caption reports
    the current frame rate and image dimensions.

    The demonstration runs for up to 160 seconds and can be terminated
    early by pressing ESC.

    The test uses the existing SCREEN display surface and the WIDTH
    and HEIGHT variables defined by the surrounding test module.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the interactive bloom effect demonstration.

        Initialize the city image and clock, render the background,
        and apply bloom with an oscillating intensity parameter.
        Continue until 160 seconds have elapsed or ESC is pressed.

        :return: None
        """
        background = pygame.image.load("../Assets/city.jpg").convert()
        image = pygame.transform.smoothscale(background, (WIDTH, HEIGHT))

        image_copy = image.copy()
        pygame.display.set_caption("Test bloom")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        V = 0.5
        BPF = 255
        t = time.time()
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            SCREEN.blit(image, (0, 0))

            bloom(SCREEN, BPF, fast_=True)

            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            pygame.display.set_caption(
                "Test bloom %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            if BPF >= 255.0:
                V *= -1
                BPF = 255.0
            elif BPF <= 0.0:
                V *= -1
                BPF = 0

            BPF += V
            if time.time() - t > 160:
                break


class TestShaderFisheye24Inplace(unittest.TestCase):
    """
    Test the fisheye shader using a Pygame display.

    Load and resize an image with transparency, then generate a fisheye
    mapping model centered on the display. Apply the fisheye effect to
    the working surface and use the pixel at the top-left corner as
    the color key for transparency.

    Restore the original background after each frame to prevent the
    distortion from accumulating. Display the result for up to five
    seconds, allowing the user to exit early by pressing ESC.

    The window caption reports the current frame rate and image
    dimensions. The test uses the existing SCREEN display surface
    and the WIDTH and HEIGHT variables defined by the surrounding module.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the interactive fisheye shader demonstration.

        Initialize the source image and fisheye mapping model, repeatedly
        apply the distortion, configure the color key, and render the
        result until five seconds have elapsed or ESC is pressed.

        :return: None
        """
        background = pygame.image.load("../Assets/px.png").convert(24)
        background = pygame.transform.smoothscale(background, (WIDTH, HEIGHT))
        background.convert()
        image = background.copy()

        pygame.display.set_caption("Test fisheye")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        fisheye_model = fisheye_footprint(WIDTH, HEIGHT, WIDTH >> 1, HEIGHT >> 1)

        t = time.time()
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            fisheye(image, fisheye_model)

            p = image.get_at((0, 0))
            image.set_colorkey(p)

            SCREEN.blit(image, (0, 0))
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test fisheye %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            image = background.copy()
            if time.time() - t > 5:
                break


class TestShaderTvScanlineInplace(unittest.TestCase):
    """
    Test the TV scanline shader using a Pygame display.

    Load and resize an image with an alpha channel, then apply the
    tv_scan effect with a scanline spacing of two and interlacing enabled.
    Initialize the CRT flicker state on each iteration before applying
    the effect.

    Display the processed image over a dark red background for up to
    ten seconds, allowing the user to exit early by pressing ESC.
    The window caption reports the current frame rate and image dimensions.

    The test uses the existing SCREEN display surface and the WIDTH
    and HEIGHT variables defined by the surrounding test module.

    :return: None
    """

    # pylint: disable=too-many-statements
    # noinspection PyTypeChecker
    @staticmethod
    def runTest() -> None:
        """
        Execute the interactive TV scanline demonstration.

        Initialize the background image, clock, and starting frame value.
        Update the CRT flicker state, apply the scanline effect, and render
        the result until ten seconds have elapsed or ESC is pressed.

        :return: None
        """
        background = pygame.image.load("../Assets/px.png").convert_alpha()
        background = pygame.transform.smoothscale(background, (WIDTH, HEIGHT))

        image = background.copy()
        pygame.display.set_caption("Test tv_scan")

        FRAME = 10
        CLOCK = pygame.time.Clock()
        GAME = True
        t = time.time()

        while GAME:
            init_crt_flicker()
            # pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            SCREEN.fill((50, 0, 0))

            tv_scan(
                image,
                space=2,
                frame=FRAME,
                interlaced=True
            )

            SCREEN.blit(image, (0, 0))
            pygame.display.flip()
            CLOCK.tick()
            # FRAME += 1
            # FRAME %= 10

            pygame.display.set_caption(
                "Test tv_scan %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            if time.time() - t > 10:
                break


class Testwavelength2rgb(unittest.TestCase):
    """
    Test wavelength2rgb and inspect the generated wavelength color values.

    Convert a wavelength of 610 nm to an RGB value and print the result.
    Construct a mapping array defining wavelength ranges for the custom
    color mapping, then generate a two-column RGB spectrum array covering
    wavelengths from 380 nm through 749 nm.

    Each wavelength is converted to an RGB triplet using custom_map.
    The same triplet is stored in both columns of the spectrum array.
    The method also prints the RGB result for custom_map at wavelength 2.

    This test performs calculations and prints values; it does not
    display the generated spectrum in the Pygame window.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the wavelength-to-RGB conversion demonstration.

        Calculate and print the RGB value for a wavelength of 610 nm,
        generate the spectrum array using custom_map, and print an
        additional custom mapping result.

        :return: None
        """
        pygame.display.set_caption("Test wavelength2rgb")
        rgb = wavelength2rgb(610)
        print(rgb)
        arr = numpy.array([
            0, 1,  # Violet
            0, 1,  # Blue
            0, 1,  # Green
            0, 1,  # Yellow
            2, 650,  # Orange
            651, 750  # Red
        ], numpy.int32)

        # Allocate an array for 370 wavelengths, with two RGB triplets
        # stored per wavelength.
        spectrum_array = numpy.empty((370, 2, 3), numpy.uint8)

        # Generate RGB values for wavelengths from 380 to 749 nm.
        for i in range(380, 750):
            r, g, b = custom_map(i, arr, 1.0)
            k = i - 380

            # Store the same RGB triplet in both columns.
            spectrum_array[k, 0, 0] = r
            spectrum_array[k, 0, 1] = g
            spectrum_array[k, 0, 2] = b
            spectrum_array[k, 1, 0] = r
            spectrum_array[k, 1, 1] = g
            spectrum_array[k, 1, 2] = b

        # Optional rendering loop, currently disabled.
        # while 1:
        #     SCREEN.fill((50, 10, 10))
        #     SCREEN.blit(image, (0, 0))
        #     pygame.display.flip()

        # Print the custom RGB mapping result for input value 2.
        print(custom_map(2, arr, 1.0))


class TESTHeatmapSurface24ConvInplace(unittest.TestCase):
    """
    Test the heatmap shader using a Pygame display.

    Load and resize an image with an alpha channel, then apply the heatmap
    effect with its second argument set to True. Render the transformed
    image over a dark red background and restore the original image after
    each frame so that the effect does not accumulate.

    Display the result for up to fifteen seconds, allowing the user
    to exit early by pressing ESC. The window caption reports the
    current frame rate and image dimensions.

    The test uses the existing SCREEN display surface and the WIDTH
    and HEIGHT variables defined by the surrounding test module.

    :return: None
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Execute the interactive heatmap demonstration.

        Initialize the source image and clock, repeatedly apply heatmap,
        render the result, and restore the original image before the
        next iteration. Continue until fifteen seconds have elapsed
        or ESC is pressed.

        :return: None
        """
        background = pygame.image.load("../Assets/px.png").convert_alpha()
        background = pygame.transform.smoothscale(background, (WIDTH, HEIGHT))

        image = background.copy()
        pygame.display.set_caption("Test heatmap")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        t = time.time()
        while GAME:

            # pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            SCREEN.fill((50, 10, 10))
            heatmap(image, True)
            # SCREEN.fill((0, 0, 0))
            SCREEN.blit(image, (0, 0))
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test heatmap %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))
            image = background.copy()
            if time.time() - t > 15:
                break


class TestPredatorVisionMode(unittest.TestCase):
    """
    Test the predator_vision effect.

    Compare predator-vision rendering on two background images. The first image
    is used for the initial 90 frames without bloom; the second image is used
    afterward with bloom enabled.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the predator-vision demonstration.

        Process and display the selected background until Escape is pressed
        or the ten-second time limit is reached.

        :return: None
        """
        BACKGROUND = pygame.image.load("../Assets/background.jpg").convert()
        BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (WIDTH, HEIGHT))
        image = BACKGROUND.copy()

        BACKGROUND1 = pygame.image.load("../Assets/city.jpg").convert()
        BACKGROUND1 = pygame.transform.smoothscale(BACKGROUND1, (WIDTH, HEIGHT))
        image1 = BACKGROUND1.copy()

        pygame.display.set_caption("Test predator_vision")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        t = time.time()
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            if FRAME < 90:
                surface_ = predator_vision(
                    image.copy(), sobel_threshold=80, bpf_threshold=0,
                    bloom_threshold=0, inv_colormap=True, fast=True)
            else:
                surface_ = predator_vision(
                    image1.copy(), sobel_threshold=80, bpf_threshold=0,
                    bloom_threshold=10, inv_colormap=True, fast=True)

            # SCREEN.fill((0, 0, 0))
            SCREEN.blit(surface_, (0, 0))
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test predator_vision %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            if time.time() - t > 10:
                break


class TestShaderBloodInplace(unittest.TestCase):
    """
    Test the in-place blood effect.

    Apply a blood mask over a background image while animating the effect
    percentage between 0.0 and 1.0.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the blood-effect demonstration.

        Display the background with the animated blood overlay until Escape
        is pressed or the five-second time limit is reached.

        :return: None
        """
        background = pygame.image.load("../Assets/Aliens.jpg").convert()
        background = pygame.transform.smoothscale(background, (WIDTH, HEIGHT))

        image = background.copy()
        pygame.display.set_caption("Test blood")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        blood_surface = pygame.image.load("../Assets/redvignette.png").convert_alpha()
        blood_surface = pygame.transform.smoothscale(blood_surface, (WIDTH, HEIGHT))
        BLOOD_MASK = numpy.asarray(
            pygame.surfarray.pixels_alpha(blood_surface) / 255.0, numpy.float32)
        PERCENTAGE = 0.0
        V = 0.005
        t = time.time()
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            blood(image, BLOOD_MASK, PERCENTAGE)
            # SCREEN.fill((0, 0, 0))
            SCREEN.blit(image, (0, 0))
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test blood %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))
            image = background.copy()
            PERCENTAGE += V
            if PERCENTAGE >= 1.0:
                V *= -1
                PERCENTAGE = 1.0
            elif PERCENTAGE <= 0.0:
                V *= -1
                PERCENTAGE = 0.0
            if time.time() - t > 5:
                break


class TestShaderSharpenFilterInplace(unittest.TestCase):
    """
    Test the in-place sharpening filter.

    Apply the sharpening effect to a background image and display the result,
    restoring the original image between frames.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the sharpening-filter demonstration.

        Display the sharpened image until Escape is pressed or the ten-second
        time limit is reached.

        :return: None
        """
        background = pygame.image.load("../Assets/city.jpg").convert(24)
        background = pygame.transform.smoothscale(background, (WIDTH, HEIGHT))

        background_cp = background.copy()
        pygame.display.set_caption("Test sharpen")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        t = time.time()
        while GAME:

            # pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            sharpen(background)

            SCREEN.fill((80, 50, 50))
            SCREEN.blit(background, (0, 0))

            pygame.display.flip()

            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test sharpen %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            background = background_cp.copy()
            if time.time() - t > 10:
                break


class TestshaderFireEffect(unittest.TestCase):
    """
    Test the fire_effect function with adjust_palette_=True.

    Generate a custom heatmap palette from wavelength-based RGB values and
    use it to render a fire effect with bloom and brightness adjustment.
    The resulting surface is composited over the background using maximum
    RGBA blending.
    """

    # pylint: disable=too-many-statements
    # noinspection PyTypeChecker
    @staticmethod
    def runTest() -> None:
        """
        Run the fire-effect demonstration with custom palette adjustment.

        Build the heatmap lookup table, generate the fire surface repeatedly,
        and display the result for up to five seconds or until Escape is pressed.

        :return: None
        """

        BACKGROUND = pygame.image.load("../Assets/background.jpg")
        BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (WIDTH, HEIGHT))

        pygame.display.set_caption("Test fire_effect")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        arr = numpy.array([0, 1,  # violet
                           0, 1,  # blue
                           0, 1,  # green
                           0, 619,  # yellow
                           620, 650,  # orange
                           651, 680],  # red
                          numpy.int32)

        HEATMAP = [custom_map(i - 20, arr, 1.0) for i in range(380, 800)]
        heatmap_array = numpy.zeros((800 - 380, 3), uint8)
        heatmap_rescale = numpy.zeros(255, numpy.uint32)

        i = 0
        for t in HEATMAP:
            heatmap_array[i, 0] = t[0]
            heatmap_array[i, 1] = t[1]
            heatmap_array[i, 2] = t[2]
            i += 1
        for r in range(0, 255):
            s = int(r * (800.0 - 380.0) / 255)
            heatmap_rescale[r] = rgb_to_int(heatmap_array[s][0], heatmap_array[s][1],
                                            heatmap_array[s][2])

        heatmap_rescale = numpy.ascontiguousarray(heatmap_rescale[::-1])
        FIRE_ARRAY = numpy.zeros((HEIGHT, WIDTH), dtype=numpy.float32)
        t = time.time()
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break
            SCREEN.blit(BACKGROUND, (0, 0))

            surface_ = fire_effect(
                WIDTH, HEIGHT, 3.97 + uniform(0.002, 0.008),
                heatmap_rescale,
                FIRE_ARRAY,
                reduce_factor_=3, fire_intensity_=32,
                smooth_=True, bloom_=True, fast_bloom_=False,
                bpf_threshold_=128, low_=1, high_=WIDTH, brightness_=True,
                brightness_intensity_=0.1, adjust_palette_=True,
                hsl_=(10, 80, 1.8), transpose_=False, border_=False,
                surface_=None)

            SCREEN.blit(surface_, (0, 0), special_flags=pygame.BLEND_RGBA_MAX)

            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test fire_effect %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            if time.time() - t > 5:
                break


class TestshaderFireEffect1(unittest.TestCase):
    """
    Test the fire_effect function with adjust_palette_=False.

    Generate a custom heatmap lookup table and render the fire effect with
    bloom enabled and a different fire intensity and brightness setting.
    Composite the resulting surface over the background using additive
    RGB blending.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the fire-effect demonstration without palette adjustment.

        Build the heatmap lookup table, repeatedly generate the fire surface,
        and display the result for up to five seconds or until Escape is pressed.

        :return: None
        """
        BACKGROUND = pygame.image.load("../Assets/background.jpg")
        BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (WIDTH, HEIGHT))

        pygame.display.set_caption("Test fire_effect")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        arr = numpy.array([0, 1,  # violet
                           0, 1,  # blue
                           0, 1,  # green
                           2, 619,  # yellow
                           620, 650,  # orange
                           651, 660],  # red
                          numpy.int32)

        HEATMAP = [custom_map(i - 20, arr, 1.0) for i in range(380, 800)]
        heatmap_array = numpy.zeros((800 - 380, 3), uint8)
        heatmap_rescale = numpy.zeros(255, numpy.uint32)

        i = 0
        for t in HEATMAP:
            heatmap_array[i, 0] = t[0]
            heatmap_array[i, 1] = t[1]
            heatmap_array[i, 2] = t[2]
            i += 1
        for r in range(0, 255):
            s = int(r * (800.0 - 380.0) / 255)
            heatmap_rescale[r] = rgb_to_int(heatmap_array[s][0], heatmap_array[s][1],
                                            heatmap_array[s][2])

        heatmap_rescale = numpy.ascontiguousarray(heatmap_rescale[::-1])
        FIRE_ARRAY = numpy.zeros((HEIGHT, WIDTH), dtype=numpy.float32)
        t = time.time()
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break
            SCREEN.blit(BACKGROUND, (0, 0))
            surface_ = fire_effect(
                WIDTH, HEIGHT, 3.97 + uniform(0.002, 0.008),
                heatmap_rescale,
                FIRE_ARRAY,
                reduce_factor_=3, fire_intensity_=16,
                smooth_=True, bloom_=True, fast_bloom_=False,
                bpf_threshold_=1, low_=1, high_=WIDTH, brightness_=True,
                brightness_intensity_=0.15, adjust_palette_=False,
                hsl_=(10, 80, 1.8), transpose_=False, border_=False,
                surface_=None)

            SCREEN.blit(surface_, (0, 0), special_flags=BLEND_RGB_ADD)

            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test fire_effect %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            # if time.time() - t > 5:
            #     break


class TestLateralDampeningEffect(unittest.TestCase):
    """
    Test the lateral_dampening effect.

    Calculate a horizontal offset from the current frame and use it to shift
    the background image across the screen.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the lateral-dampening demonstration.

        Update the horizontal displacement on each frame and display the
        shifted background for up to five seconds or until Escape is pressed.

        :return: None
        """
        BACKGROUND = pygame.image.load("../Assets/background.jpg")
        BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (WIDTH, HEIGHT))

        pygame.display.set_caption("Test lateral_dampening")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        t = time.time()
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break
            # ZOOM IN
            # surf, xx, yy = dampening(BACKGROUND, FRAME, WIDTH, HEIGHT, amplitude=60,
            #                                 duration=100, freq=0.8)
            # SCREEN.blit(surf, (xx, yy))

            tm = lateral_dampening(FRAME, amplitude=40.0, duration=50, freq=2)
            SCREEN.blit(BACKGROUND, (tm, 0), special_flags=0)

            pygame.display.flip()
            CLOCK.tick(100)
            FRAME += 1
            pygame.display.set_caption(
                "Test lateral_dampening %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            if time.time() - t > 5:
                break


class TestDampeningEffect(unittest.TestCase):
    """
    Test the dampening effect.

    Generate a displaced version of the background image using frame-dependent
    parameters. Display the resulting surface at the position returned by
    dampening().
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the dampening-effect demonstration.

        Process the background on each frame, display the displaced surface,
        and update the FPS caption. Stop when Escape is pressed or after
        five seconds.

        :return: None
        """
        BACKGROUND = pygame.image.load("../Assets/background.jpg")
        BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (WIDTH, HEIGHT))

        pygame.display.set_caption("Test dampening")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        t = time.time()
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break
            surf, xx, yy = dampening(
                BACKGROUND,
                FRAME,
                WIDTH,
                HEIGHT,
                amplitude=15.0,
                duration=10,
                freq=25.0)
            # surf.convert(32, RLEACCEL)
            SCREEN.blit(surf, (xx, yy), special_flags=0)

            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test dampening %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            if time.time() - t > 5:
                break


class TestMirroringInplace(unittest.TestCase):
    """
    Test the in-place mirroring effect.

    Apply mirroring to a copy of the background image and display the result.
    Restore the original image before processing the next frame.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the mirroring demonstration.

        Apply the mirroring effect to the image in place, display it, and
        restore the background for the next frame. Stop when Escape is pressed
        or after ten seconds.

        :return: None
        """

        BACKGROUND = pygame.image.load("../Assets/Aliens.jpg").convert()
        BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (WIDTH, HEIGHT))
        image = BACKGROUND.copy()
        pygame.display.set_caption("Test mirroring")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        t = time.time()
        while GAME:

            # pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            mirroring(image)

            SCREEN.blit(image, (0, 0))
            image = BACKGROUND.copy()
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test mirroring %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            if time.time() - t > 10:
                break


class TestShaderCloudEffect(unittest.TestCase):
    """
    Test the cloud_effect shader.

    Build a grayscale heatmap lookup table and use it to render an animated
    cloud or smoke effect over a space background. The generated surface is
    combined with the background using additive RGB blending.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the cloud-effect demonstration.

        Initialize the cloud buffer and heatmap, generate the effect on each
        frame, and display the composited result. Stop when Escape is pressed
        or after five seconds.

        :return: None
        """
        WIDTH = 1024
        HEIGHT = 768
        BACKGROUND = pygame.image.load("../Assets/space1.jpg")
        BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (WIDTH, HEIGHT))

        pygame.display.set_caption("Test cloud/Smoke shader")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        CLOUD_ARRAY = numpy.zeros((HEIGHT, WIDTH), dtype=numpy.float32)

        heatmap_rescale = numpy.zeros(256 * 2 * 3, numpy.uint32)

        arr1 = create_line_gradient_rgb(255, (0, 0, 0), (255, 255, 255))
        arr2 = create_line_gradient_rgb(255, (255, 255, 255), (0, 0, 0))
        arr3 = numpy.concatenate((arr1, arr2), axis=None)
        i = 0
        for r in range(0, 1530, 3):
            heatmap_rescale[i] = rgb_to_int(arr3[r], arr3[r + 1], arr3[r + 2])
            i += 1
        t = time.time()
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break
            SCREEN.blit(BACKGROUND, (0, 0))

            surface_ = cloud_effect(
                WIDTH, HEIGHT, 3.970 + uniform(0.002, 0.008),
                heatmap_rescale,
                CLOUD_ARRAY,
                reduce_factor_=3, cloud_intensity_=randint(60, 80),
                smooth_=True, bloom_=True, fast_bloom_=True,
                bpf_threshold_=80, low_=0, high_=WIDTH, brightness_=True,
                brightness_intensity_=0.15,
                transpose_=False, surface_=None, blur_=True)

            SCREEN.blit(surface_, (0, 0), special_flags=BLEND_RGB_ADD)

            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test cloud_effect %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            if time.time() - t > 5:
                break


class TestTunnelRender24(unittest.TestCase):
    """
    Test the tunnel_render24 effect.

    Precompute the tunnel mapping tables and render an animated tunnel using
    the background image as its texture. Composite the rendered surface over
    a second space image with additive RGB blending.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the tunnel-rendering demonstration.

        Precompute the tunnel data, render each frame using a frame-dependent
        animation value, and display the result. Stop when Escape is pressed
        or after five seconds.

        :return: None
        """
        WIDTH = 800
        HEIGHT = 800

        BCK1 = pygame.image.load("../Assets/space2.jpg").convert()
        BCK1 = pygame.transform.smoothscale(BCK1, (WIDTH, HEIGHT))
        BACKGROUND = pygame.image.load("../Assets/space1.jpg")
        BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (WIDTH, HEIGHT))
        black_hole = pygame.image.load("../Assets/Aura3.png").convert_alpha()
        black_hole = pygame.transform.smoothscale(black_hole, (512, 1024))
        sprites, b = burst_surface(black_hole, (128, 128), force_convert=True, has_alpha=True, verbose=True)


        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        distances, angles, shades, scr_data = precompute_tunnel_tables(WIDTH, HEIGHT, BACKGROUND)
        dest_array = numpy.empty((WIDTH * HEIGHT * 4), numpy.uint8)

        t = time.time()
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            SCREEN.blit(BCK1, (0, 0))
            # SCREEN.fill((0, 0, 0, 0))
            surface_ = tunnel_render24(
                FRAME * 8,
                WIDTH,
                HEIGHT,
                WIDTH >> 1,
                HEIGHT >> 1,
                distances,
                angles,
                shades,
                scr_data,
                dest_array
            )
            # pygame.time.delay(15)
            SCREEN.blit(surface_, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

            SCREEN.blit(
                sprites[FRAME % len(sprites)],
                ((WIDTH >> 1) - 64, (HEIGHT >> 1) - 64)
                # special_flags = pygame.BLEND_RGB_ADD
            )

            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test tunnel %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))
            if time.time() - t > 5:
                break


class TestTunnelRender32(unittest.TestCase):
    """
    Test the tunnel_render32 effect.

    Precompute the tunnel mapping tables and render an animated tunnel using
    an image with alpha transparency as its texture. Composite the rendered
    output over a background image using additive RGB blending.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the 32-bit tunnel-rendering demonstration.

        Initialize the tunnel lookup tables and destination buffer, render
        successive frames, and display the composited output. Stop when Escape
        is pressed or after five seconds.

        :return: None
        """
        WIDTH = 800
        HEIGHT = 800

        BCK1 = pygame.image.load("../Assets/space2.jpg").convert()
        BCK1 = pygame.transform.smoothscale(BCK1, (WIDTH, HEIGHT))
        BACKGROUND = pygame.image.load("../Assets/space2_seamless_alpha.jpg")
        BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (WIDTH, HEIGHT))

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        distances, angles, shades, scr_data = precompute_tunnel32_tables(WIDTH, HEIGHT, BACKGROUND)
        dest_array = numpy.empty((WIDTH * HEIGHT * 4), numpy.uint8)
        t = time.time()
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            SCREEN.blit(BCK1, (0, 0))

            surface_ = tunnel_render32(
                FRAME * 5,
                WIDTH,
                HEIGHT,
                WIDTH >> 1,
                HEIGHT >> 1,
                distances,
                angles,
                shades,
                scr_data,
                dest_array
            )
            # pygame.time.delay(15)
            SCREEN.blit(surface_, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test tunnel %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))
            if time.time() - t > 5:
                break


class TestShaderRipple(unittest.TestCase):
    """
    Test the CPU-based ripple effect.

    Simulate water-like ripples by updating two height-field arrays and
    converting the resulting RGB array into a surface. Random disturbances
    introduce new ripples, which are additively blended over the background.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the CPU ripple demonstration.

        Initialize the ripple buffers, occasionally introduce random
        disturbances, and update and display the ripple surface each frame.
        Stop when Escape is pressed or after five seconds.

        :return: None
        """
        # WIDTH = 800
        # HEIGHT = 800

        BACKGROUND = pygame.image.load("../Assets/space2.jpg").convert()
        BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (WIDTH, HEIGHT))

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        W2 = WIDTH >> 1
        H2 = HEIGHT >> 1

        current = numpy.zeros((W2, H2), dtype=numpy.float32)
        previous = numpy.zeros((W2, H2), dtype=numpy.float32)
        array_ = numpy.full((W2, H2, 3), 0, numpy.uint8)

        image = BACKGROUND.copy()
        t = time.time()
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            SCREEN.blit(BACKGROUND, (0, 0))

            rnd = randint(0, 1000)
            if rnd > 900:
                m = randint(1000, 10000)
                previous[randint(0, W2 - 1), randint(0, H2 - 1)] = m

            previous, current = ripple(W2, H2, previous, current, array_)

            surf = make_surface(asarray(array_, dtype=uint8))
            surf = smoothscale(surf, (WIDTH, HEIGHT))
            image.blit(surf, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)

            SCREEN.blit(image, (0, 0))

            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test ripple rain drop effect %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))
            image = BACKGROUND.copy()
            if time.time() - t > 5:
                break


def ripple_2(previous, current):
    """
    Calculate one ripple-simulation step using CuPy arrays.

    Roll the previous height field along both axes to obtain neighbouring
    values, combine them with the current field, and apply a damping factor.

    :param previous: Previous ripple height field stored on the GPU.
    :param current: Current ripple height field stored on the GPU.
    :return: The previous and updated current height fields.
    """
    val = (cupy.roll(previous, 1, axis=0).astype(dtype=cupy.float32) +
           cupy.roll(previous, -1, axis=0).astype(dtype=cupy.float32) +
           cupy.roll(previous, 1, axis=1).astype(dtype=cupy.float32) +
           cupy.roll(previous, -1, axis=1).astype(dtype=cupy.float32)) / float(2.0) - current.astype(
        dtype=cupy.float32)

    current = (val * 0.98).astype(dtype=cupy.float32)

    return previous, current


pygame.font.init()
FONT = pygame.font.SysFont("Arial", 15)


def show_fps(screen_, fps_, avg_) -> list:
    """
    Draw the current and average frame rates in the upper-left corner.

    Render the current FPS value and, when available, the average FPS value.
    Limit the retained history to the most recent 200 entries.

    :param screen_: Pygame surface on which to draw the FPS information.
    :param fps_: Current frame rate.
    :param avg_: List of frame-rate samples used to calculate the average.
    :return: The updated frame-rate history.
    """
    fps = str(f"fps: {fps_: .3f}")
    av = sum(avg_) / len(avg_) if len(avg_) > 0 else 0

    fps_text = FONT.render(fps, 1, pygame.Color("coral"))
    screen_.blit(fps_text, (10, 0))

    if av != 0:
        av = str(f"avg: {av: .3f}")
        avg_text = FONT.render(av, 1, pygame.Color("coral"))
        screen_.blit(avg_text, (80, 0))
    if len(avg_) > 200:
        avg_ = avg_[200:]
    return avg_


class TestShaderRippleGpu(unittest.TestCase):
    """
    Test the GPU-based ripple effect.

    Use CuPy arrays and a GPU ripple kernel to simulate disturbances caused
    by mouse movement and randomly generated events. Display the updated
    texture after each GPU processing step and overlay the current and average
    frame rates.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the GPU ripple demonstration.

        Skip the test when CuPy is unavailable. Otherwise, initialize the
        texture and ripple buffers, inject disturbances, run the GPU effect,
        and display the updated image and FPS information until Escape is pressed.

        :return: None
        """
        if not _CUPY:
            return

        width = 900
        height = 600

        texture = pygame.image.load('../Assets/background2.jpg').convert()
        texture = pygame.transform.smoothscale(texture, (width, height))
        texture.set_colorkey((0, 0, 0, 0), pygame.RLEACCEL)
        texture.set_alpha(None)

        BACKGROUND = pygame.image.load("../Assets/background2.jpg").convert()
        BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (width, height))
        BACKGROUND.set_colorkey((0, 0, 0, 0), pygame.RLEACCEL)

        pygame.display.init()
        # pygame.display.set_mode((800,600), pygame.SCALED, 32)

        pygame.init()

        clock = pygame.time.Clock()
        FRAME = 0
        STOP_GAME = False

        current = cupy.empty((width, height), dtype=cupy.float32)
        previous = cupy.empty((width, height), dtype=cupy.float32)
        texture_array = cupy.asarray(pygame.surfarray.array3d(texture), dtype=cupy.uint8)
        back_array = cupy.asarray(pygame.surfarray.pixels3d(BACKGROUND), dtype=cupy.uint8)

        # TWEAKS
        cget_fps = clock.get_fps
        event_pump = pygame.event.pump
        event_get = pygame.event.get
        get_key = pygame.key.get_pressed
        get_pos = pygame.mouse.get_pos
        flip = pygame.display.flip

        # Controls the amount of visual texture displacement produced by the ripple.
        visual_distorsion = 1 / 1024

        # Controls the strength of the ripple disturbance generated by mouse movement.
        intensity = 5
        # Controls the dispersion behaviour of the simulated ripple.
        dispersion = 1 / 256

        grid, block = grid_block(width, height)
        avg = []
        while not STOP_GAME:

            pygame.display.set_caption("DEMO ripple effect GPU : FPS %s " % round(cget_fps(), 2))

            event_pump()

            keys = get_key()
            # SCREEN.fill((0, 0, 0, 0))
            for event in event_get():

                if keys[pygame.K_ESCAPE]:
                    STOP_GAME = True
                    break

                if event.type == pygame.MOUSEMOTION:
                    mouse_pos = pygame.math.Vector2(get_pos())

                    previous[int(mouse_pos.x % width), int(mouse_pos.y % height)] = 2 ** 12

            rnd = randint(0, 1000)

            if rnd > 820:
                previous[randint(0, width - 2), randint(0, height - 2)] = 2 ** 10

            # METHOD 1
            # previous_, current_ = ripple_2(current_, previous_)
            # bck_cp[:, :, 0:3] = current_.reshape((w, h, 1))
            #
            # surf = pygame.image.frombuffer(bck_cp.transpose(1, 0, 2).tobytes(), (w, h), "RGB")
            # BACKGROUND.blit(surf, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
            # SCREEN.blit(BACKGROUND, (0, 0))
            # BACKGROUND = BACKGROUND_COPY.copy()

            SCREEN.fill((0, 0, 0))

            # METHOD 2
            previous, current = ripple_effect_gpu(
                grid,
                block,
                width,
                height,
                current,
                previous,
                texture_array,
                back_array,
                dispersion,
                visual_distorsion
            )

            surf = pygame.image.frombuffer(
                back_array.transpose(1, 0, 2).tobytes(), (width, height), "RGB")
            SCREEN.blit(surf, (0, 0))

            clock.tick()
            t = clock.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            FRAME += 1
            flip()
        pygame.mixer.stop()


class TestRgbSplit(unittest.TestCase):
    """
    Test the RGB channel-splitting effect by repeatedly applying
    a horizontal channel offset to a background image.

    The test displays the processed image in a Pygame window, updates
    the frame rate in the window caption, and runs for up to 10 seconds.
    Press ESC to exit early.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load and scale the background image, prepare a contiguous RGB
        pixel array, and apply the RGB split effect on each frame.

        The effect is applied in place to the image surface using
        split_channels_inplace() with an offset of -10.

        The display loop ends when ESC is pressed or after 10 seconds.

        :return: None
        """

        BACKGROUND = pygame.image.load("../Assets/background.jpg").convert()
        BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (WIDTH, HEIGHT))

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        image = BACKGROUND.copy()
        im_copy = image.copy()
        rgb_copy = numpy.ascontiguousarray(array3d(im_copy))
        t = time.time()
        while GAME:

            # pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            split_channels_inplace(
                image,
                -10,
                rgb_copy
            )

            SCREEN.blit(image, (0, 0))

            pygame.display.flip()

            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test rgb split effect %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            image = BACKGROUND.copy()

            if time.time() - t > 10:
                break


class TestShaderHorizontalGlitch24Inplace(unittest.TestCase):
    """
    Test the in-place horizontal glitch effect on a background image.

    The effect introduces horizontal image distortions whose parameters
    are supplied to horizontal_glitch(). The processed image is displayed
    in a Pygame window, with the current frame rate shown in its caption.

    The test runs for up to 5 seconds or until ESC is pressed.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load and scale the background image, then repeatedly apply
        horizontal_glitch() to the image surface.

        The glitch parameters are fixed except for the final argument,
        which changes according to the current frame number.

        The display loop ends when ESC is pressed or after 5 seconds.

        :return: None
        """
        # WIDTH = 800
        # HEIGHT = 600

        BACKGROUND = pygame.image.load("../Assets/background.jpg").convert()
        BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (WIDTH, HEIGHT))

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        image = BACKGROUND.copy()
        t = time.time()
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            horizontal_glitch(image, 1.0, 0.08, FRAME % 100)

            SCREEN.blit(image, (0, 0))

            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test horizontal glitch effect %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))
            image = BACKGROUND.copy()
            if time.time() - t > 5:
                break


class TestShaderHeatwave24VerticalInplace(unittest.TestCase):
    """
    Test the vertical heatwave effect by applying heat convection
    distortions to a background image.

    The amplitude and sigma parameters are randomized on each frame,
    producing variations in the apparent heat-induced distortion.
    The resulting image is displayed in a Pygame window.

    The test runs for up to 5 seconds or until ESC is pressed.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load and scale the background image, then apply heatconvection()
        repeatedly with randomized amplitude and sigma values.

        The processed surface is displayed each frame, and the window
        caption reports the current frame rate.

        The display loop ends when ESC is pressed or after 5 seconds.

        :return: None
        """
        # WIDTH = 800
        # HEIGHT = 600

        BACKGROUND = pygame.image.load("../Assets/background.jpg").convert()
        BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (WIDTH, HEIGHT))

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True

        image = BACKGROUND.copy()
        t = time.time()
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            b = 0.1
            heatconvection(
                surface_=image,
                amplitude=b * uniform(150, 800),
                center=0,
                sigma=uniform(2, 4),
                mu=b * 2
            )

            SCREEN.blit(image, (0, 0))

            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            pygame.display.set_caption(
                "Test heatwave effect %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))
            image = BACKGROUND.copy()
            if time.time() - t > 5:
                break


class TestShaderCartoon(unittest.TestCase):
    """
    Test the cartoon-style image effect.

    The test applies cartoon() to a background image using configurable
    median filtering, color quantization, Sobel edge detection, and
    embossing options. The processed surface is displayed in a Pygame
    window, with the frame rate shown in the window caption.

    The test runs for up to 20 seconds or until ESC is pressed.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load and scale the background image, then repeatedly generate
        a cartoon-style rendering using cartoon().

        The effect uses a median kernel of 5, a color value of 24,
        a Sobel threshold of 8, additive RGB blending, and embossing.
        The displayed background is refreshed on each iteration.

        The display loop ends when ESC is pressed or after 20 seconds.

        :return: None
        """

        # Load the background image
        BACKGROUND = pygame.image.load("../Assets/background.jpg").convert()
        BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (WIDTH, HEIGHT))

        bck = BACKGROUND.copy()
        pygame.display.set_caption("demo cartoon effect")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        t = time.time()

        while GAME:

            pygame.event.pump()

            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            surf = cartoon(
                bck,
                median_kernel=5,
                color=24,
                sobel_threshold=8,
                flag=BLEND_RGB_ADD,
                emboss_image=True,
                emboss_flag=0

            )

            SCREEN.blit(surf, (0, 0))

            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            pygame.display.set_caption(
                "Test shader cartoon %s fps "
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

            bck.blit(BACKGROUND, (0, 0))

            if time.time() - t > 20:
                break


class TestShaderBlend24(unittest.TestCase):
    """
    Test the 24-bit image blending and transition effect.

    The test blends two background images using a percentage that
    gradually increases from 0 to 100 and then decreases back to 0.
    The resulting transition is displayed in a Pygame window.
    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load and scale two 24-bit background images, then repeatedly
        blend them using the current transition percentage.

        The percentage oscillates between 0 and 100, allowing the
        transition between the source and destination images to be
        observed continuously. The window caption displays the
        transition percentage and current frame rate.

        :return: None
        """

        # Load the background image
        BACKGROUND = pygame.image.load("../Assets/background.jpg").convert(24)
        BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (WIDTH, HEIGHT))

        DESTINATION = pygame.image.load("../Assets/Aliens.jpg").convert(24)
        DESTINATION = pygame.transform.smoothscale(DESTINATION, (WIDTH, HEIGHT))
        assert BACKGROUND.get_size() == DESTINATION.get_size()

        pygame.display.set_caption("demo blend inplace")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        VALUE = 0
        V = +0.2

        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            transition = blend(
                source=BACKGROUND, destination=DESTINATION, percentage=VALUE)

            SCREEN.blit(transition, (0, 0))

            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            pygame.display.set_caption(
                "Demo blend effect/transition %s percent; %s fps"
                "(%sx%s)" % (round(VALUE, 2), round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))
            VALUE += V

            if VALUE >= 100:
                VALUE = 100
                V = -0.2
            if VALUE <= 0:
                VALUE = 0
                V = 0.2


class TestDirtLens(unittest.TestCase):
    """
    Test the dirt lens effect using a background image and lens dirt
    texture.

    The effect combines the selected lens texture with the background
    using additive RGB blending. Its light parameter varies over time
    to demonstrate changes in the effect's intensity.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load the background and lens dirt textures, then repeatedly
        apply dirt_lens() with a changing light parameter.

        The rendered image and current frame rate are displayed in a
        Pygame window. The light parameter oscillates between -1.0
        and 0.2 to demonstrate the effect at different intensities.

        Press ESC to exit the test.

        :return: None
        """
        IMAGE = pygame.image.load("../Assets/Aliens.jpg").convert()
        IMAGE = pygame.transform.smoothscale(IMAGE, (WIDTH, HEIGHT))
        IMAGE_COPY = IMAGE.copy()

        dirt_lens_image = [
            pygame.image.load("../Assets/Bokeh__Lens_Dirt_9.jpg").convert(),
            pygame.image.load("../Assets/Bokeh__Lens_Dirt_38.jpg").convert(),
            pygame.image.load("../Assets/Bokeh__Lens_Dirt_46.jpg").convert(),
            pygame.image.load("../Assets/Bokeh__Lens_Dirt_50.jpg").convert(),
            pygame.image.load("../Assets/Bokeh__Lens_Dirt_54.jpg").convert(),
            pygame.image.load("../Assets/Bokeh__Lens_Dirt_67.jpg").convert()
        ]

        lens = dirt_lens_image[0]
        lens = pygame.transform.scale(lens, (WIDTH, HEIGHT)).convert()
        lens_copy = lens.copy()

        pygame.display.set_caption("demo Dirt Lens effect")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        VALUE = 0.2
        V = -0.005
        freetype.init(cache_size=64, resolution=72)
        FONT = freetype.SysFont('ARIALBLACK', size=18)
        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            dirt_lens(
                IMAGE,
                flag_=BLEND_RGB_ADD,
                lens_model_=lens,
                light_=VALUE
            )

            SCREEN.blit(IMAGE, (0, 0))

            image, rect = FONT.render(
                "FPS %s" % round(CLOCK.get_fps(), 2),
                fgcolor=(255, 255, 255, 255),
                style=STYLE_NORMAL,
                size=15)

            SCREEN.blit(image, (100, 100))
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            pygame.display.set_caption(
                "Demo Dirt Lens effect %s percent; %s fps"
                "(%sx%s)" % (round(VALUE, 2), round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))
            VALUE += V

            if VALUE >= 0.2:
                VALUE = 0.2
                V = -0.005
            if VALUE <= -1.0:
                VALUE = -1.0
                V = 0.005

            # IMAGE = IMAGE_COPY.copy()
            IMAGE.blit(IMAGE_COPY, (0, 0))


class TestLight_CPU(unittest.TestCase):
    """
    Test the CPU-based light rendering effect.

    The test renders a radial light texture over a background image.
    The light follows the mouse cursor, and its appearance is
    controlled by intensity, color, smoothing, saturation, bloom,
    threshold, and heat parameters.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Initialize the Pygame display, load the background and radial
        light textures, and expose their pixel arrays for processing.

        Each frame, render_light_effect24() calculates the lit region
        based on the mouse position. The resulting surface is displayed
        with the light centered around the cursor where possible.
        The frame rate and its running history are displayed on screen.

        Press ESC to exit the test.

        :return: None
        """

        SCREENRECT = pygame.Rect(0, 0, 800, 600)
        pygame.display.init()
        SCREEN = pygame.display.set_mode((800, 600), pygame.DOUBLEBUF, 32)
        pygame.init()
        background = pygame.image.load('../Assets/Aliens.jpg').convert()
        background.set_alpha(None)

        background = pygame.transform.smoothscale(background, (800, 800))
        background_rgb = pygame.surfarray.pixels3d(background)

        pygame.display.set_caption("demo light effect")

        light = pygame.image.load('../Assets/Radial8.png').convert_alpha()
        light = pygame.transform.smoothscale(light, (400, 400))
        lw, lh = light.get_size()
        lw2, lh2 = lw >> 1, lh >> 1

        lalpha = pygame.surfarray.pixels_alpha(light)

        c = numpy.asarray([128.0 / 255.0, 128.0 / 255.0, 200.0 / 255.0], numpy.float32)
        MOUSE_POS = [0, 0]
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []
        while GAME:

            pygame.event.pump()
            for event in pygame.event.get():
                if event.type == pygame.MOUSEMOTION:
                    MOUSE_POS = event.pos
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # lit_surface, sw, sh = area24_cc(
            #     MOUSE_POS[0], MOUSE_POS[1], background_rgb, lalpha, intensity=3.0, color=c,
            #     smooth=False, saturation=False, sat_value=0.4, bloom=False)
            lit_surface, sw, sh = render_light_effect24(
                MOUSE_POS[0],
                MOUSE_POS[1],
                background_rgb,
                lalpha,
                intensity=5,
                color=c,
                smooth=False,
                saturation=False,
                sat_value=0.2,
                bloom=False,
                threshold=64,
                heat=True
            )

            if sw < lw and MOUSE_POS[0] <= lw - lw2:
                xx = 0
            else:
                xx = MOUSE_POS[0] - lw2

            if sh < lh and MOUSE_POS[1] <= lh - lh2:
                yy = 0
            else:
                yy = MOUSE_POS[1] - lh2

            SCREEN.fill((0, 0, 0))
            SCREEN.blit(lit_surface, (xx, yy))  # , special_flags=pygame.BLEND_RGBA_ADD)

            CLOCK.tick(2000)
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()

            FRAME += 1

            pygame.display.set_caption(
                "Test light CPU %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))


class TestLight_GPU(unittest.TestCase):
    """
    Test the GPU-based light rendering effect.

    The test uses CuPy to process the background RGB array and radial
    light alpha mask on the GPU. The light follows the mouse cursor
    and is composited onto the display using additive RGBA blending.

    The test is skipped when CuPy is unavailable.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Check for CuPy availability, then prepare the background image
        and radial light mask for GPU processing.

        Each frame, area24_gpu() calculates the light effect using the
        current mouse position, intensity, and color. The resulting
        surface is positioned around the cursor and blended onto the
        display. The frame rate and its running history are displayed.

        Press ESC to exit the test.

        :return: None
        """
        if not _CUPY:
            return

        """

        :return:  void
        """

        background = pygame.image.load('../Assets/Aliens.jpg').convert()
        background.set_alpha(None)

        background = pygame.transform.smoothscale(background, (800, 800))
        background_rgb = cupy.asarray(pygame.surfarray.pixels3d(background), dtype=cupy.uint8)
        background_rgb = background_rgb.transpose(1, 0, 2)

        back = background.copy()
        back.set_alpha(255)

        pygame.display.set_caption("demo GPU light effect")

        light = pygame.image.load('../Assets/Radial8.png').convert_alpha()
        light = pygame.transform.smoothscale(light, (600, 600))
        lalpha = cupy.asarray(pygame.surfarray.pixels_alpha(light), dtype=cupy.uint8)

        lw, lh = light.get_size()
        lw2, lh2 = lw >> 1, lh >> 1

        c = cupy.array([128.0 / 255.0, 128.0 / 255.0, 200.0 / 255.0], numpy.float32)
        MOUSE_POS = [0, 0]
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []
        while GAME:

            pygame.event.pump()
            for event in pygame.event.get():
                if event.type == pygame.MOUSEMOTION:
                    MOUSE_POS = event.pos
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            lit_surface, sw, sh = area24_gpu(
                MOUSE_POS[0], MOUSE_POS[1], background_rgb, lalpha, intensity=8.0, color=c)

            if sw < lw and MOUSE_POS[0] <= lw - lw2:
                xx = 0
            else:
                xx = MOUSE_POS[0] - lw2

            if sh < lh and MOUSE_POS[1] <= lh - lh2:
                yy = 0
            else:
                yy = MOUSE_POS[1] - lh2

            SCREEN.fill((0, 0, 0))
            SCREEN.blit(lit_surface, (xx, yy), special_flags=pygame.BLEND_RGBA_ADD)
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            pygame.display.set_caption(
                "Demo light GPU %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))


FULL_VIDEO = []
PATH_TEXTURE = '../Assets/'
VIDEO_FLAGS = pygame.HWSURFACE
SCREEN_BIT_DEPTH = 32


class Testhsv_effect(unittest.TestCase):
    """
    Test the HSV color effect applied directly to a Pygame surface.

    The test progressively changes the hue-related effect parameter
    from 0 to 1 over a full 360-degree cycle. The processed image is
    displayed alongside the current frame rate.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load and scale an image, then repeatedly apply hsv_effect()
        using a parameter derived from the current angle.

        The angle increases by 0.1 degrees per frame and wraps around
        at 360 degrees. The original image is restored before each
        iteration so the effect is applied to an unmodified source.

        Press ESC to exit the display loop.

        :return: None
        """

        image = pygame.image.load('../Assets/px.png').convert_alpha()
        image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))
        image_copy = image.copy()

        angle = 0

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        pygame.display.set_caption("hsv_effect testing")

        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            hsv_effect(image, angle / 360.0)

            SCREEN.fill((0, 0, 0))
            SCREEN.blit(image, (0, 0))

            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            angle += 0.1

            angle = angle % 360

            image = image_copy.copy()

            pygame.display.set_caption(
                "hsv_effect %s fps"
                "(%sx%s), angle: %s degrees" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT, round(angle)))

        return


class Testhsv3d(unittest.TestCase):
    """
    Test the HSV effect operating on a three-dimensional RGB pixel array.

    The test obtains the image's pixel array using Pygame's surfarray
    interface and passes it to hsv3d(). The effect parameter changes
    continuously to demonstrate the color transformation over a
    complete 360-degree cycle.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load and scale an image, obtain its RGB pixel array, and apply
        hsv3d() repeatedly with an angle-dependent parameter.

        The transformed pixel array is blitted to the display, and the
        frame rate and current angle are shown in the window caption.
        The source image is restored before each iteration.

        Press ESC to exit the display loop.

        :return: None
        """

        image = pygame.image.load('../Assets/px.png').convert_alpha()
        image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))
        image_copy = image.copy()
        array3d = pygame.surfarray.pixels3d(image)

        angle = 0
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        pygame.display.set_caption("hsv3d testing")

        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            hsv3d(array3d, angle / 360.0)

            SCREEN.fill((0, 0, 0))
            pygame.surfarray.blit_array(SCREEN, array3d)

            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            angle += 0.1

            angle = angle % 360

            image = image_copy.copy()
            array3d = pygame.surfarray.pixels3d(image)

            pygame.display.set_caption(
                "hsv3d %s fps"
                "(%sx%s), angle %s degrees" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT, round(angle)))

        return


class Testhsv1d(unittest.TestCase):
    """
    Test the HSV effect operating on a one-dimensional pixel buffer.

    The test loads a 24-bit image and passes its raw buffer to hsv1d().
    The effect parameter advances by one degree per frame, allowing
    the transformation to be observed across a complete cycle.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load and scale a 24-bit image, retrieve its buffer and bytesize,
        and repeatedly apply hsv1d() with the current angle parameter.

        The image is restored from its saved copy before each iteration.
        The display shows the processed image, while the window caption
        reports the frame rate and current angle.

        Press ESC to exit the display loop.

        :return: None
        """

        image = pygame.image.load('../Assets/px.png').convert()
        image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))
        image_copy = image.copy()
        bytesize = image.get_bytesize()
        angle = 0
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        pygame.display.set_caption("hsv1d testing")

        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            hsv1d(image.get_buffer(), angle / 360.0, bytesize, has_alpha=False)

            SCREEN.fill((80, 20, 20))
            SCREEN.blit(image, (0, 0))

            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            angle += 1

            angle = angle % 360

            image = image_copy.copy()

            pygame.display.set_caption(
                "hsv1d %s fps"
                "(%sx%s), angle %s degrees" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT, round(angle)))

        return


class Testhsv1d_cp(unittest.TestCase):
    """
    Test the HSV effect using the hsv1d_cp() buffer-processing function.

    The test uses a 32-bit image with alpha and passes its raw buffer
    to hsv1d_cp(). The returned byte data is used to construct a new
    Pygame surface, which is displayed while the angle changes.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load and scale an image with alpha, then repeatedly process its
        pixel buffer with hsv1d_cp() using an angle-dependent parameter.

        Convert the returned buffer into a Pygame surface using the
        BGRA pixel format. The frame rate and current angle are shown
        in the window caption.

        Press ESC to exit the display loop.

        :return: None
        """

        image = pygame.image.load('../Assets/px.png').convert_alpha()
        image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))
        image_copy = image.copy()
        bytesize = image.get_bytesize()
        angle = 0
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        pygame.display.set_caption("hsv1d_cp testing")

        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            arr = hsv1d_cp(image.get_buffer(), angle / 360.0, bytesize, has_alpha=True)
            image = pygame.image.frombuffer(arr, (WIDTH, HEIGHT), "BGRA")

            SCREEN.fill((80, 20, 20))
            SCREEN.blit(image, (0, 0))

            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            angle += 1

            angle = angle % 360

            image = image_copy.copy()

            pygame.display.set_caption(
                "hsv1d_cp %s fps"
                "(%sx%s), angle %s degrees" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT, round(angle)))

        return


class Testhsl3d(unittest.TestCase):
    """
    Test the HSL effect operating on a three-dimensional RGB pixel array.

    The test obtains the image's pixel array through pixels3d() and
    passes it to hsl3d(). The effect parameter changes continuously
    to demonstrate the color transformation over a full angle cycle.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load and scale a 24-bit image, obtain its RGB pixel array,
        and repeatedly apply hsl3d() using the current angle parameter.

        The pixel array is released after processing before the image
        is displayed. The original image is restored for the next
        iteration, and the angle advances by 0.1 degrees per frame.
        The window caption reports the frame rate and current angle.

        Press ESC to exit the display loop.

        :return: None
        """

        image = pygame.image.load('../Assets/px.png').convert(24)
        image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))
        image_copy = image.copy()
        # array3d = pygame.surfarray.pixels3d(image)
        array3d = pixels3d(image)

        angle = 0
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        pygame.display.set_caption("hsl3d testing")

        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            hsl3d(array3d, angle / 360.0)
            del array3d
            # SCREEN.fill((0, 0, 0))
            SCREEN.blit(image, (0, 0))

            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            angle += 0.1

            angle = angle % 360

            image = image_copy.copy()
            array3d = pygame.surfarray.pixels3d(image)

            pygame.display.set_caption(
                "hsl3d %s fps"
                "(%sx%s), angle %s degrees" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT, round(angle)))
            avg = avg[:100]
        return


class Testhsl1d(unittest.TestCase):
    """
    Test the HSL effect operating on a one-dimensional pixel buffer.

    The test loads an image with alpha and applies hsl1d() directly
    to its pixel buffer. The effect parameter changes progressively
    to demonstrate the color transformation over a complete cycle.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load and scale an image with alpha, retrieve its pixel buffer
        and bytesize, and repeatedly apply hsl1d() using an angle-based
        parameter.

        The original image is restored after each frame to prevent
        successive transformations from accumulating. The display
        shows the processed image, frame rate, and current angle.

        Press ESC to exit the display loop.

        :return: None
        """

        image = pygame.image.load('../Assets/px.png').convert_alpha()
        image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))
        image_copy = image.copy()

        bytesize = image.get_bytesize()

        angle = 0
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        pygame.display.set_caption("hsl1d testing")

        while GAME:

            # pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            hsl1d(image.get_buffer(), angle / 360.0, bytesize, has_alpha=True)

            SCREEN.fill((80, 20, 20))
            SCREEN.blit(image, (0, 0))

            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            angle += 1

            angle = angle % 360

            image = image_copy.copy()

            pygame.display.set_caption(
                "hsl1d %s fps"
                "(%sx%s), angle %s degrees" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT, round(angle)))

        return


class Testhsl1d_cp(unittest.TestCase):
    """
    Test the HSL effect using the hsl1d_cp() pixel-buffer function.

    The test loads a 24-bit image and processes its buffer to produce
    transformed pixel data. The returned data is converted into a
    Pygame surface for display while the effect parameter changes.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load and scale a 24-bit image, then repeatedly process its
        pixel buffer with hsl1d_cp() using an angle-based parameter.

        The returned buffer is used to create a surface in BGR format.
        The original image is restored after each frame, and the window
        caption displays the frame rate and current angle.

        Press ESC to exit the display loop.

        :return: None
        """

        image = pygame.image.load('../Assets/px.png').convert(24)
        image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))
        image_copy = image.copy()

        angle = 0
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        pygame.display.set_caption("hsl1d_cp testing")

        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            arr = hsl1d_cp(image.get_buffer(), angle / 360.0, bytesize=image.get_bytesize(), has_alpha=False)
            image = pygame.image.frombuffer(arr, (WIDTH, HEIGHT), "BGR")

            SCREEN.fill((0, 0, 0))
            SCREEN.blit(image, (0, 0))

            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1
            angle += 0.1

            angle = angle % 360

            image = image_copy.copy()

            pygame.display.set_caption(
                "hsl1d_cp %s fps"
                "(%sx%s), angle %s degrees" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT, round(angle)))

        return


class Testinvert3d(unittest.TestCase):
    """
    Test the image inversion effect on a three-dimensional RGB array.

    The test obtains the image's pixel array with pixels3d() and
    passes it to invert3d() to invert the color values. The modified
    image is displayed, then restored before the next iteration.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load and scale an image with alpha, obtain its RGB pixel array,
        and repeatedly apply invert3d() to the array.

        The array view is released after processing so the image can
        be displayed and restored from its original copy. The window
        caption reports the frame rate and image dimensions.

        Press ESC to exit the display loop.

        :return: None
        """

        image = pygame.image.load('../Assets/px.png').convert_alpha()
        image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))
        image_copy = image.copy()
        array3d = pixels3d(image)

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        pygame.display.set_caption("invert3d testing")

        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            invert3d(array3d)
            del array3d
            SCREEN.fill((0, 0, 0))
            SCREEN.blit(image, (0, 0))

            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            image = image_copy.copy()
            array3d = pixels3d(image)

            pygame.display.set_caption(
                "invert3d %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testinvert1d(unittest.TestCase):
    """
    Test the image inversion effect on a one-dimensional pixel buffer.

    The test uses a 24-bit image and calls invert1d() directly on its
    buffer to invert the image's color values. The original image is
    restored between frames so each iteration starts from the source.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load and scale a 24-bit image, then repeatedly apply invert1d()
        to its pixel buffer with alpha processing disabled.

        Display the inverted image and frame rate, then restore the
        original image before the next iteration.

        Press ESC to exit the display loop.

        :return: None
        """

        image = pygame.image.load('../Assets/px.png').convert(24)
        image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))
        image_copy = image.copy()

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        pygame.display.set_caption("invert1d testing")

        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            invert1d(image.get_buffer(), False)

            SCREEN.fill((0, 0, 0))
            SCREEN.blit(image, (0, 0))

            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            image = image_copy.copy()

            pygame.display.set_caption(
                "invert1d %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testinvert1d_cp(unittest.TestCase):
    """
    Test the image inversion effect using invert1d_cp().

    The test processes a 32-bit image buffer and constructs a new
    Pygame surface from the returned BGRA pixel data. The inverted
    image is displayed and the source image is restored each frame.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load and scale an image with alpha, then repeatedly call
        invert1d_cp() to invert its pixel-buffer color values.

        Convert the returned buffer into a BGRA surface for display.
        Restore the original image after each frame and update the
        window caption with the current frame rate and dimensions.

        Press ESC to exit the display loop.

        :return: None
        """

        image = pygame.image.load('../Assets/px.png').convert_alpha()
        image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))
        image_copy = image.copy()

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        pygame.display.set_caption("invert1d_cp testing")

        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            arr3d = invert1d_cp(image.get_buffer(), format_32=True)
            image = pygame.image.frombuffer(arr3d, (WIDTH, HEIGHT), "BGRA")

            SCREEN.fill((0, 0, 0))
            SCREEN.blit(image, (0, 0))

            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            image = image_copy.copy()

            pygame.display.set_caption(
                "invert1d_cp %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testbrightness_exclude(unittest.TestCase):
    """
    Test the brightness exclusion effect on a display surface.

    The test fills the screen with a uniform background color, displays
    an image, and applies brightness_exclude() using that background
    color and a threshold value. This demonstrates how the effect
    treats pixels according to their brightness and color.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Load and scale an image, then repeatedly draw it over a solid
        background and apply brightness_exclude() to the display.

        The effect is called with a threshold of 0.5 and the same color
        used to fill the screen. The frame rate is displayed while the
        original image is restored between iterations.

        Press ESC to exit the display loop.

        :return: None
        """

        image = pygame.image.load('../Assets/px.png').convert_alpha()
        image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))
        image_copy = image.copy()

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        pygame.display.set_caption("brightness_exclude testing")

        while GAME:

            pygame.event.pump()
            for _ in pygame.event.get():

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            SCREEN.fill((80, 10, 10))
            SCREEN.blit(image, (0, 0))

            brightness_exclude(SCREEN, 0.5, color_=(80, 10, 10))

            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            image = image_copy.copy()

            pygame.display.set_caption(
                "brightness_exclude %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testbrightness_bpf(unittest.TestCase):
    """
    Test the brightness_bpf method.

    Loads and scales an RGB image to the configured display dimensions.
    Applies brightness adjustment with a factor of 0.5 and a brightness
    protection threshold of 200.

    The effect is applied to the image in place. The original image
    is restored after each frame to prevent cumulative processing.

    Displays the processed image and its FPS in a Pygame window.
    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive brightness_bpf visual and performance test."""

        # Load the source image, convert it to the display pixel format,
        # and resize it to match the configured display dimensions.
        image = pygame.image.load('../Assets/px.png').convert()
        image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))

        # Preserve the original pixels so the effect can be tested
        # independently on every frame.
        image_copy = image.copy()

        # Initialize the frame counter, FPS clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Identify the active test in the Pygame window title bar.
        pygame.display.set_caption("brightness_bpf testing")

        # Continue rendering frames until the user requests an exit.
        while GAME:

            # Process pending events and check whether ESC has been pressed.
            pygame.event.pump()
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply brightness adjustment with brightness protection.
            brightness_bpf(image, 0.5, bpf_threshold=200)

            # Clear the display and draw the processed image.
            SCREEN.fill((8, 0, 0))
            SCREEN.blit(image, (0, 0))

            # Measure the current frame rate and update the FPS display.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the completed frame and update the frame counter.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the original pixels before processing the next frame.
            image.blit(image_copy, (0, 0))

            # Update the window title with the current FPS and image dimensions.
            pygame.display.set_caption(
                "brightness_bpf %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testbpf(unittest.TestCase):
    """
    Test the bpf method.

    Loads a 24-bit RGB image and resizes it to the configured display
    dimensions. Applies the brightness protection filter with a
    threshold of 60.

    Restores the original image after each frame to avoid cumulative
    filtering. Displays the result and the current FPS in a Pygame
    window.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive bpf visual and performance test."""

        # Load the source image as a 24-bit surface and resize it.
        image = pygame.image.load('../Assets/px.png').convert(24)
        image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))

        # Save the unprocessed image for restoration between frames.
        image_copy = image.copy()

        # Initialize the frame counter, FPS clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Set the test name in the window title bar.
        pygame.display.set_caption("bpf testing")

        # Run the rendering loop until ESC is pressed.
        while GAME:

            # Process events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the brightness protection filter with threshold 60.
            bpf(image, threshold=60)

            # Clear the display and draw the filtered image.
            SCREEN.fill((8, 0, 0))
            SCREEN.blit(image, (0, 0))

            # Collect the current FPS and render the FPS indicator.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Display the rendered frame and update timing information.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the source pixels before the next filtering pass.
            image = image_copy.copy()

            # Show the current FPS and configured image dimensions.
            pygame.display.set_caption(
                "bpf %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testdithering(unittest.TestCase):
    """
    Test the dithering method.

    Loads an image with per-pixel alpha support and resizes it to
    800x600 pixels. Applies the dithering effect and displays the
    resulting image in a Pygame window.

    Restores the original image after each frame to ensure that
    each iteration starts with the same source pixels.

    Displays the current FPS. Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive dithering visual and performance test."""

        # Load an image with per-pixel alpha support and resize it.
        image = pygame.image.load('../Assets/px.png').convert_alpha()
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original image for reuse on subsequent frames.
        image_copy = image.copy()

        # Initialize frame timing, the loop flag, and the FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Identify the active test in the window title bar.
        pygame.display.set_caption("dithering testing")

        # Render frames until the user presses ESC.
        while GAME:

            # Handle pending events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply dithering and use the returned surface for display.
            image = dithering(image)

            # Clear the background and draw the processed image.
            SCREEN.fill((50, 0, 0))
            SCREEN.blit(image, (0, 0))

            # Measure the FPS and draw its indicator.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the frame and update the timing information.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the original image before the next iteration.
            image = image_copy.copy()

            # Update the window title with the current FPS and dimensions.
            pygame.display.set_caption(
                "dithering %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testdithering_inplace(unittest.TestCase):
    """
    Test the dithering_inplace method.

    Loads a 24-bit RGB image and resizes it to 800x600 pixels.
    Applies dithering directly to the supplied surface.

    Restores the original image after each frame to prevent
    successive iterations from processing previously modified pixels.

    Displays the processed image and current FPS in a Pygame window.
    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive in-place dithering test."""

        # Load a 24-bit RGB image and resize it to the test resolution.
        image = pygame.image.load('../Assets/px.png').convert(24)
        image = pygame.transform.smoothscale(image, (800, 600))

        # Keep a copy of the source image for frame-by-frame restoration.
        image_copy = image.copy()

        # Initialize the frame counter, clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Set the window title to identify the tested method.
        pygame.display.set_caption("dithering_inplace testing")

        # Continue until the user presses ESC.
        while GAME:

            # Process events and check for an exit request.
            pygame.event.pump()
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply dithering directly to the existing surface.
            dithering_inplace(image)

            # Clear the background and display the modified surface.
            SCREEN.fill((50, 0, 0))
            SCREEN.blit(image, (0, 0))

            # Measure the frame rate and update its display.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the frame and update the timing information.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the original pixels before the next processing pass.
            image = image_copy.copy()

            # Update the window title with the current FPS and dimensions.
            pygame.display.set_caption(
                "dithering_inplace %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testdithering_atkinson(unittest.TestCase):
    """
    Test the dithering_atkinson method.

    Loads a 24-bit RGB image and resizes it to 800x600 pixels.
    Applies Atkinson dithering to produce the processed image.

    Restores the original image after each frame so that the effect
    is repeatedly applied to the same source image.

    Displays the output and FPS in a Pygame window.
    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive Atkinson dithering test."""

        # Load the image as a 24-bit RGB surface and resize it.
        image = pygame.image.load('../Assets/px.png').convert(24)
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original pixels for subsequent frames.
        image_copy = image.copy()

        # Initialize frame timing, the loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Set the window title.
        pygame.display.set_caption("dithering_atkinson testing")

        # Render frames until ESC is pressed.
        while GAME:

            # Process events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply Atkinson dithering and retain the returned surface.
            image = dithering_atkinson(image)

            # Clear the background and display the processed image.
            SCREEN.fill((50, 0, 0))
            SCREEN.blit(image, (0, 0))

            # Measure FPS and draw the FPS indicator.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Display the frame and update the frame timing.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the original image for the next iteration.
            image = image_copy.copy()

            # Display the current FPS and configured dimensions in the title.
            pygame.display.set_caption(
                "dithering_atkinson %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testconvert_27(unittest.TestCase):
    """
    Test the convert_27 method.

    Loads an image with per-pixel alpha support and resizes it to
    800x600 pixels. Applies the convert_27 pixel conversion effect.

    Restores the original image after each frame to keep the test
    independent of previous processing iterations.

    Displays the processed image and current FPS in a Pygame window.
    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive convert_27 visual and performance test."""

        # Load the source image with per-pixel alpha support and resize it.
        image = pygame.image.load('../Assets/px.png').convert_alpha()
        image = pygame.transform.smoothscale(image, (800, 600))

        # Save the original pixels for restoration after each frame.
        image_copy = image.copy()

        # Initialize the frame counter, clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Set the window title.
        pygame.display.set_caption("convert_27 testing")

        # Continue displaying frames until ESC is pressed.
        while GAME:

            # Process events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the pixel conversion effect to the image.
            convert_27(image)

            # Clear the background and display the processed surface.
            SCREEN.fill((50, 0, 0))
            SCREEN.blit(image, (0, 0))

            # Measure the FPS and update its on-screen display.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the frame and update the timing information.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the original pixels before the next conversion.
            image = image_copy.copy()

            # Update the title with the FPS and configured dimensions.
            pygame.display.set_caption(
                "convert_27 %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testbilateral(unittest.TestCase):
    """
    Test the bilateral method.

    Loads an image with per-pixel alpha support and resizes it to
    800x600 pixels. Applies the bilateral filter with parameters
    16, 18, and 3.

    Restores the original image after each frame to avoid cumulative
    filtering and displays the processed result with an FPS counter.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive bilateral filter test."""

        # Load the image with per-pixel alpha support and resize it.
        image = pygame.image.load('../Assets/px.png').convert_alpha()
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original image for each filtering iteration.
        image_copy = image.copy()

        # Initialize the frame counter, FPS clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Identify the active test in the window title bar.
        pygame.display.set_caption("bilateral testing")
        SCREEN.fill((0, 0, 0, 0))
        # Continue running until the user requests an exit.
        while GAME:

            # Process events and check whether ESC has been pressed.
            pygame.event.pump()
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the bilateral filter with the selected parameters.
            image = bilateral(image, 25, 30, 3)

            # Clear the background and draw the filtered image.
            # SCREEN.fill((50, 0, 0))
            SCREEN.blit(image, (0, 0))

            # Measure FPS and display the current performance indicator.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the frame and update the timing information.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the original image before applying the filter again.
            image = image_copy.copy()

            # Display the FPS and configured dimensions in the title bar.
            pygame.display.set_caption(
                "bilateral %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testemboss(unittest.TestCase):
    """
    Test the emboss method.

    Loads a background image, converts it to the display pixel format,
    and resizes it to 800x600 pixels. Applies the emboss effect with
    a parameter value of 0.

    Restores the original pixels after each frame to prevent
    cumulative processing.

    Displays the processed image and current FPS in a Pygame window.
    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive emboss visual and performance test."""

        # Load the background image and resize it to the test resolution.
        image = pygame.image.load('../Assets/background.jpg').convert()
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original pixels for restoration between frames.
        image_copy = image.copy()

        # Initialize the frame counter, clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Set the test name in the window title bar.
        pygame.display.set_caption("emboss testing")

        # Run the rendering loop until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the emboss effect with a parameter value of zero.
            image = emboss(image, 0)

            # Draw the processed image onto the display.
            SCREEN.blit(image, (0, 0))

            # Measure FPS and update the on-screen FPS indicator.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the frame and update the timing information.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the original pixels without replacing the surface.
            image.blit(image_copy, (0, 0))

            # Display the current FPS and image dimensions in the title.
            pygame.display.set_caption(
                "emboss %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testemboss_gray(unittest.TestCase):
    """
    Test the emboss_gray method.

    Loads an image with per-pixel alpha support and resizes it to
    800x600 pixels. Applies the grayscale emboss effect.

    Restores the original image after each frame so that every
    iteration processes the same source pixels.

    Displays the processed image and current FPS in a Pygame window.
    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive grayscale emboss test."""

        # Load the source image with per-pixel alpha support and resize it.
        image = pygame.image.load('../Assets/px.png').convert_alpha()
        image = pygame.transform.smoothscale(image, (800, 600))

        # Save the original image for restoration after each frame.
        image_copy = image.copy()

        # Initialize frame timing, the loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Set the window title.
        pygame.display.set_caption("emboss_gray testing")

        # Continue rendering until ESC is pressed.
        while GAME:

            # Process events and check for an exit request.
            pygame.event.pump()
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the grayscale emboss effect.
            image = emboss_gray(image)

            # Clear the background and draw the processed image.
            SCREEN.fill((50, 0, 0))
            SCREEN.blit(image, (0, 0))

            # Measure FPS and display the performance indicator.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the frame and update the frame timing.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the original pixels for the next iteration.
            image = image_copy.copy()

            # Update the window title with the current FPS and dimensions.
            pygame.display.set_caption(
                "emboss_gray %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testemboss_inplace(unittest.TestCase):
    """
    Test the emboss_inplace method using a temporary NumPy pixel buffer.

    Loads a 24-bit RGB image and resizes it to 800x600 pixels.
    Creates a contiguous NumPy array from the original image's RGB
    pixel data and transposes its axes to match the expected buffer
    layout.

    Passes the prepared array to emboss_inplace through tmp_array.
    Restores the original surface after each frame.

    Displays the processed image and FPS in a Pygame window.
    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive in-place emboss visual and performance test."""

        # Load the source image as a 24-bit RGB surface and resize it.
        image = pygame.image.load('../Assets/px.png').convert()
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original image for restoration after each frame.
        image_copy = image.copy()

        # Extract RGB pixels, transpose the axes to (height, width, channels),
        # and create a contiguous array suitable for the temporary pixel buffer.
        pixel_copy = numpy.ascontiguousarray(
            array3d(image_copy).transpose(1, 0, 2))

        # Initialize frame timing, the loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Identify the tested implementation in the window title bar.
        pygame.display.set_caption("emboss3d_inplace_c testing")

        # Continue rendering until the user presses ESC.
        while GAME:

            # Process queued events and check for the exit key.
            # pygame.event.pump() is unnecessary here because pygame.event.get()
            # also pumps the event queue.
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the in-place emboss effect using the prepared pixel buffer.
            emboss_inplace(image, tmp_array=pixel_copy)

            # Clear the display and draw the processed surface.
            SCREEN.fill((50, 30, 30))
            SCREEN.blit(image, (0, 0))

            # Measure FPS and draw the current performance indicator.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the completed frame and update timing information.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the original surface pixels before the next iteration.
            image = image_copy.copy()

            # Display the current FPS and configured dimensions in the title.
            pygame.display.set_caption(
                "emboss3d_inplace_c %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testemboss1d(unittest.TestCase):
    """
    Test the emboss1d method.

    Loads an image with per-pixel alpha support and resizes it to
    800x600 pixels. Passes the image dimensions, its pixel buffer,
    a None auxiliary argument, and an enabled flag to emboss1d.

    Displays the processed image and current FPS in a Pygame window.
    Restores the original image after each frame to prevent cumulative
    processing.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive emboss1d visual and performance test."""

        # Load the source image with per-pixel alpha support and resize it.
        image = pygame.image.load('../Assets/px.png').convert_alpha()
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original image for restoration between frames.
        image_copy = image.copy()

        # Initialize the frame counter, FPS clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Identify the active test in the Pygame window title bar.
        pygame.display.set_caption("emboss1d testing")

        # Continue rendering until the user presses ESC.
        while GAME:

            # Process pending events and check for an exit request.
            pygame.event.pump()
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the 1D emboss effect directly to the image pixel buffer.
            emboss1d(800, 600, image.get_buffer(), None, True)

            # Clear the display background and draw the processed image.
            SCREEN.fill((50, 0, 0))
            SCREEN.blit(image, (0, 0))

            # Measure the current FPS and update the on-screen FPS indicator.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the frame and update the frame timing.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the original pixels before processing the next frame.
            image = image_copy.copy()

            # Update the title with the FPS and configured display dimensions.
            pygame.display.set_caption(
                "emboss1d %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testbilinear(unittest.TestCase):
    """
    Test the bilinear method.

    Loads an image with per-pixel alpha support and resizes it to
    800x600 pixels. Applies bilinear resampling with a target size
    of 600x600 pixels.

    Displays the resized image and current FPS in a Pygame window.
    Restores the original image after each frame so that every
    iteration starts with the same source image.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive bilinear resampling test."""

        # Load the source image with per-pixel alpha support and resize it.
        image = pygame.image.load('../Assets/px.png').convert_alpha()
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original image for reuse on subsequent frames.
        image_copy = image.copy()

        # Initialize the frame counter, FPS clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Set the window title to identify the tested method.
        pygame.display.set_caption("bilinear testing")

        # Render frames until the user requests an exit.
        while GAME:

            # Process pending events and check whether ESC has been pressed.
            pygame.event.pump()
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Resize the image to 600x600 pixels using bilinear resampling.
            image = bilinear(image, (600, 600))  # , 2, 2)

            # Clear the background and draw the resized image.
            SCREEN.fill((50, 0, 0))
            SCREEN.blit(image, (0, 0))

            # Measure the current FPS and display the FPS indicator.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the frame and update the timing information.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the original image for the next resampling operation.
            image = image_copy.copy()

            # Update the title with the FPS and configured display dimensions.
            pygame.display.set_caption(
                "bilinear %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testsepia_1d(unittest.TestCase):
    """
    Test the sepia_1d method.

    Loads an image with per-pixel alpha support and resizes it to
    800x600 pixels. Retrieves the surface byte size and applies
    the 1D sepia effect to its pixel buffer.

    Creates a one-dimensional NumPy array view over the surface's
    byte buffer, using four bytes per pixel and uint8 elements.
    Calls sepia_1d with 32-bit pixel format processing enabled.

    Displays the processed image and current FPS in a Pygame window.
    Restores the original image after each frame.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive 1D sepia visual and performance test."""

        # Define the dimensions used for the pixel buffer.
        w = 800
        h = 600

        # Load the image with per-pixel alpha support and resize it.
        image = pygame.image.load('../Assets/px.png').convert_alpha()
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original image for restoration between frames.
        image_copy = image.copy()

        # Retrieve the surface's bytes per pixel.
        bytesize = image.get_bytesize()

        # Initialize the frame counter, FPS clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Set the window title to identify the tested method.
        pygame.display.set_caption("sepia_1d testing")

        # Apply an initial sepia conversion to the surface buffer.
        sepia_1d(image.get_buffer(), bytesize, False)

        # Continue rendering until ESC is pressed.
        while GAME:

            # pygame.event.get() processes pending events.
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Create a one-dimensional uint8 NumPy view over the surface buffer.
            # The view contains four bytes per pixel for the 32-bit surface.
            # Apply the sepia effect with 32-bit format processing enabled.
            sepia_1d(
                rgb_array=numpy.ndarray(
                    shape=(w * h * 4),
                    buffer=image.get_view('1'),
                    dtype=uint8),
                bytesize=4,
                format_32=True)

            # Clear the background and display the processed image.
            SCREEN.fill((50, 20, 20))
            SCREEN.blit(image, (0, 0))

            # Measure FPS and draw the on-screen FPS indicator.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the completed frame and update timing information.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the original image before the next sepia operation.
            image = image_copy.copy()

            # Update the title with the FPS and configured display dimensions.
            pygame.display.set_caption(
                "sepia_1d %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testsepia_3d(unittest.TestCase):
    """
    Test the sepia_3d method.

    Loads a 24-bit RGB image and resizes it to 800x600 pixels.
    Obtains a three-dimensional pixel-array view of the Pygame
    surface using pixels3d and passes it to sepia3d.

    Displays the processed image and current FPS in a Pygame window.
    Restores the original image after each frame to prevent cumulative
    sepia processing.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive 3D sepia visual and performance test."""

        # Load the source image as a display-compatible RGB surface and resize it.
        image = pygame.image.load('../Assets/px.png').convert()
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original pixels for restoration between frames.
        image_copy = image.copy()

        # Initialize the frame counter, FPS clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Identify the active test in the window title bar.
        pygame.display.set_caption("sepia_3d testing")

        # Render frames until the user requests an exit.
        while GAME:

            # Process pending events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Obtain a writable (width, height, 3) RGB pixel view and apply sepia.
            # The returned view must not be used after the surface is replaced.
            sepia3d(pixels3d(image))

            # Clear the background and display the processed image.
            SCREEN.fill((50, 20, 20))
            SCREEN.blit(image, (0, 0))

            # Measure the current FPS and update the on-screen indicator.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the frame and update the timing information.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the original image before the next sepia operation.
            image = image_copy.copy()

            # Display the current FPS and configured dimensions in the title bar.
            pygame.display.set_caption(
                "sepia_3d %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testmedian(unittest.TestCase):
    """
    Test the median method.

    Loads the city image, converts it to the display pixel format,
    and resizes it to 800x600 pixels.

    Applies median filtering with a kernel size of 5, the fast
    implementation disabled, a reduction factor of 3, and mode 0.

    Displays the processed image and current FPS in a Pygame window.
    The image is not explicitly restored between frames, allowing
    successive calls to operate on the previously processed result.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive median filter visual and performance test."""

        # Load the city image and convert it to the display pixel format.
        image = pygame.image.load('../Assets/city.jpg').convert()

        # Resize the source image to the test resolution.
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original image for optional restoration.
        image_copy = image.copy()

        # Initialize the frame counter, FPS clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Identify the active test in the Pygame window title bar.
        pygame.display.set_caption("median testing")

        # Continue rendering until the user presses ESC.
        while GAME:

            # Process pending events and check for an exit request.
            pygame.event.pump()
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply median filtering with the selected parameters.
            median(
                image,
                kernel_size=5,
                fast=False,
                reduce_factor=3,
                mode=0
            )

            # Draw the processed image.
            # The display is not cleared before blitting the surface.
            SCREEN.blit(image, (0, 0))

            # Measure the current FPS and draw the FPS indicator.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the frame and update the timing information.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Update the title with the current FPS and display dimensions.
            pygame.display.set_caption(
                "median %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


# TODO: Investigate why the painting effect does not work as expected.
class Testpainting(unittest.TestCase):
    """
    Test the painting method.

    Loads the background image, converts it to the display pixel format,
    and resizes it to 800x600 pixels.

    Applies the painting effect to the image and displays the result
    in a Pygame window. Restores the original image after each frame
    so that each iteration starts with the same source pixels.

    Displays the current FPS. Press ESC to exit the test.

    Note:
        This test is marked for further investigation because the
        painting effect currently does not work as expected.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive painting effect visual and performance test."""

        # Load the background image and convert it to the display format.
        image = pygame.image.load('../Assets/background.jpg').convert()

        # Resize the image to the test resolution.
        image = pygame.transform.smoothscale(image, (800, 600))

        # Save the original pixels for restoration after each frame.
        image_copy = image.copy()

        # Initialize the frame counter, FPS clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Set the window title to identify the tested effect.
        pygame.display.set_caption("painting testing")

        # Continue rendering until the user requests an exit.
        while GAME:

            # Retrieve pending events and check whether ESC has been pressed.
            # pygame.event.get() also processes the event queue.
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the painting effect to the image.
            painting(image)

            # Display the processed image without clearing the background.
            SCREEN.blit(image, (0, 0))

            # Measure FPS and draw the on-screen FPS indicator.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the frame and update the timing information.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the original image before the next processing pass.
            image = image_copy.copy()

            # Update the window title with the current FPS and dimensions.
            pygame.display.set_caption(
                "painting %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testpixels(unittest.TestCase):
    """
    Test the pixels method.

    Loads the city image, converts it to the display pixel format,
    and resizes it to 800x600 pixels.

    Applies the pixels effect with parameters 3 and 3, then displays
    the processed image in a Pygame window.

    Restores the original image after each frame to prevent cumulative
    processing and displays the current FPS.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive pixels effect visual and performance test."""

        # Load the city image and convert it to the display pixel format.
        image = pygame.image.load('../Assets/city.jpg').convert()

        # Resize the image to the test resolution.
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original image for restoration between frames.
        image_copy = image.copy()

        # Initialize the frame counter, FPS clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Identify the active test in the window title bar.
        pygame.display.set_caption("pixels testing")

        # Continue rendering until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the pixels effect with the selected parameters.
            pixels(image, 3, 3)

            # Display the processed image without clearing the display.
            SCREEN.blit(image, (0, 0))

            # Measure FPS and update the FPS indicator.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the frame and update the frame timing.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the original image for the next processing iteration.
            image = image_copy.copy()

            # Display the current FPS and configured dimensions in the title.
            pygame.display.set_caption(
                "pixels %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testsobel(unittest.TestCase):
    """
    Test the sobel method.

    Loads an image with per-pixel alpha support and resizes it to
    800x600 pixels.

    Applies the Sobel edge-detection operator with a threshold of 64
    and greyscale output disabled.

    Displays the processed image and current FPS in a Pygame window.
    Restores the original image after each frame so that each iteration
    starts with the same source pixels.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the interactive Sobel edge-detection visual and performance test."""

        # Load the source image with per-pixel alpha support.
        image = pygame.image.load('../Assets/px.png').convert_alpha()

        # Resize the image to the test resolution.
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original image for restoration after each frame.
        image_copy = image.copy()

        # Initialize the frame counter, FPS clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Identify the active test in the window title bar.
        pygame.display.set_caption("sobel testing")

        # Continue rendering until the user presses ESC.
        while GAME:

            # Process pending events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply Sobel edge detection with greyscale output disabled.
            sobel(
                image,
                threshold=64,
                greyscale=False
            )

            # Clear the display and draw the processed image.
            SCREEN.fill((50, 0, 0))
            SCREEN.blit(image, (0, 0))

            # Measure the current FPS and update the FPS indicator.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the frame and update the timing information.
            pygame.display.flip()
            CLOCK.tick()
            FRAME += 1

            # Restore the original pixels before the next Sobel pass.
            image = image_copy.copy()

            # Update the title with the current FPS and configured dimensions.
            pygame.display.set_caption(
                "sobel %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT))

        return


class Testsobel_1d(unittest.TestCase):
    """
    Test the sobel_1d method.

    Load and resize an image with an alpha channel, then apply the
    one-dimensional Sobel edge-detection operation using raw pixel buffers.

    The source image buffer is passed to sobel_1d together with the
    destination buffer, image dimensions, pixel format, and edge-detection
    options. The resulting image is displayed in a Pygame window with an FPS
    counter.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        # Define the dimensions expected by the Sobel function.
        w = 800
        h = 600

        # Load the image and convert it to a format with an alpha channel.
        image = pygame.image.load('../Assets/px.png').convert_alpha()

        # Resize the source image to the dimensions used by the test.
        image = pygame.transform.smoothscale(image, (w, h))

        # Preserve the original image for use as the destination buffer and
        # as a reference copy of the initial pixel data.
        # grey(image)
        image_copy = image.copy()

        # Initialize the frame counter, frame-rate clock, loop flag,
        # and history of measured FPS values.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Set the initial window title.
        pygame.display.set_caption("sobel_1d testing")

        # Continue processing frames until the user requests an exit.
        while GAME:

            # Process pending events and inspect keyboard input.
            pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply Sobel edge detection using raw pixel buffers.
            # The source buffer comes from image, while image_copy supplies
            # the separate destination buffer.
            sobel_1d(
                w,
                h,
                image.get_buffer(),
                image.get_bytesize(),
                image_copy.get_buffer(),
                threshold=64,
                has_alpha=True,
                greyscale=False
            )

            # Clear the display using a dark red background.
            SCREEN.fill((50, 0, 0))

            # Draw the image currently held in image.
            SCREEN.blit(image, (0, 0))

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Increment the frame counter.
            FRAME += 1

            # The original reset operation is intentionally left disabled.
            # image = image_copy.copy()

            # Display the current FPS and configured window dimensions.
            pygame.display.set_caption(
                "sobel_1d %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

        return


class Testsobel_fast(unittest.TestCase):
    """
    Test the sobel_fast method.

    Load and resize an image, convert it to greyscale, and apply the
    optimized Sobel edge-detection operation on each frame.

    The returned surface replaces the current image and is displayed in a
    Pygame window with an FPS counter. The original image is restored after
    each frame so that every iteration starts with the same input.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:

        # Load the image and retain its alpha channel.
        image = pygame.image.load('../Assets/px.png').convert_alpha()

        # Resize the image to the dimensions used by the test.
        image = pygame.transform.smoothscale(image, (800, 600))

        # Convert the image to greyscale before applying the Sobel filter.
        grey(image)

        # Preserve the initial image so it can be restored after each frame.
        image_copy = image.copy()

        # Initialize the frame counter, frame-rate clock, loop flag,
        # and history of measured FPS values.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Set the initial window title.
        pygame.display.set_caption("sobel_fast testing")

        # Run the effect continuously until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Exit the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the optimized Sobel filter.
            # Use a threshold of 64, factor 1, and greyscale output.
            # Keep the returned surface because the function may return
            # a surface distinct from the input.
            image = sobel_fast(
                image,
                threshold=64,
                factor=1,
                greyscale=True
            )

            # Clear the display using a dark red background.
            SCREEN.fill((50, 0, 0))

            # Draw the filtered image.
            SCREEN.blit(image, (0, 0))

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Increment the frame counter.
            FRAME += 1

            # Restore the original greyscale image before the next iteration.
            image = image_copy.copy()

            # Display the current FPS and configured window dimensions.
            pygame.display.set_caption(
                "sobel_fast %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

        return


class Testsharpen_1d(unittest.TestCase):
    """
    Test the sharpen_1d method.

    Load and resize an image with an alpha channel, then apply the
    one-dimensional sharpening operation using the image dimensions and
    its pixel buffer.

    The modified image is displayed in a Pygame window with an FPS counter.
    The original image is restored after each frame so that each iteration
    processes the same input.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:

        # Define the dimensions expected by the sharpening function.
        w = 800
        h = 600

        # Load the image and convert it to a format with an alpha channel.
        image = pygame.image.load('../Assets/px.png').convert_alpha()

        # Resize the image to the dimensions used by the test.
        image = pygame.transform.smoothscale(image, (w, h))

        # Preserve the original image for restoring the input each frame.
        # grey(image)
        image_copy = image.copy()

        # Initialize the frame counter, frame-rate clock, loop flag,
        # and history of measured FPS values.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Set the initial window title.
        pygame.display.set_caption("sharpen_1d testing")

        # Continue processing frames until ESC is pressed.
        while GAME:

            # Process pending events and inspect keyboard input.
            pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the one-dimensional sharpening operation directly
            # to the image buffer.
            # format_32=True indicates that the function should use
            # the expected 32-bit pixel format.
            sharpen_1d(
                w,
                h,
                image.get_buffer(),
                format_32=True
            )

            # Clear the display using a dark red background.
            SCREEN.fill((50, 0, 0))

            # Draw the sharpened image.
            SCREEN.blit(image, (0, 0))

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Increment the frame counter.
            FRAME += 1

            # Restore the original image before the next iteration.
            image = image_copy.copy()

            # Display the current FPS and configured window dimensions.
            pygame.display.set_caption(
                "sharpen_1d %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

        return


class Testsharpen_1d_cp(unittest.TestCase):
    """
    Test the sharpen_1d_cp method.

    Load and resize an image with an alpha channel, then apply the
    one-dimensional sharpening operation using the image's raw pixel buffer.

    The returned buffer is converted into a Pygame surface and displayed
    with an FPS counter. The original image is restored after each frame
    so that every iteration starts with the same input.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        # Define the dimensions expected by the sharpening function.
        w = 800
        h = 600

        # Load the image and convert it to a format with an alpha channel.
        image = pygame.image.load('../Assets/px.png').convert_alpha()

        # Resize the image to the dimensions used by the test.
        image = pygame.transform.smoothscale(image, (w, h))

        # Preserve the original image for restoring the input each frame.
        # grey(image)
        image_copy = image.copy()

        # Initialize the frame counter, frame-rate clock, loop flag,
        # and history of measured FPS values.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Set the initial window title.
        pygame.display.set_caption("sharpen_1d_cp testing")

        # Continue processing frames until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the sharpening operation to the input pixel buffer.
            # The function returns the processed pixel data.
            arr = sharpen_1d_cp(
                w,
                h,
                image.get_buffer(),
                format_32=True
            )

            # Create a Pygame surface from the returned BGRA pixel buffer.
            image = pygame.image.frombuffer(
                arr,
                (w, h),
                "BGRA"
            ).convert_alpha()

            # Clear the display using a dark red background.
            SCREEN.fill((50, 0, 0))

            # Draw the processed image.
            SCREEN.blit(image, (0, 0))

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Increment the frame counter.
            FRAME += 1

            # Restore the original image before the next iteration.
            image = image_copy.copy()

            # Display the current FPS and configured window dimensions.
            pygame.display.set_caption(
                "sharpen_1d_cp %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

        return


class Testmirroring_array(unittest.TestCase):
    """
    Test the mirroring_array method.

    Load and resize an RGB image, extract its three-dimensional pixel
    array, and pass that array to mirroring_array.

    Convert the returned array into a Pygame surface and display the
    result with an FPS counter. Restore the original image after each
    frame so that the effect is applied to the same input every time.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        # Load the image and convert it to a display-compatible RGB format.
        image = pygame.image.load('../Assets/px.png').convert()

        # Resize the image to the dimensions used by the test.
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original image for restoring the input each frame.
        # grey(image)
        image_copy = image.copy()

        # Initialize the frame counter, frame-rate clock, loop flag,
        # and history of measured FPS values.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Set the initial window title.
        pygame.display.set_caption("mirroring_array testing")

        # Continue processing frames until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            # pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Extract the image's RGB pixel array and apply the mirroring
            # operation. The result is expected to be buffer-compatible.
            arr = mirroring_array(pixels3d(image))

            # Convert the returned RGB data into a Pygame surface.
            image = pygame.image.frombuffer(arr, (800, 600), "RGB")

            # Alternative conversion helper, if supported by the project:
            # image = make_surface(arr)

            # Draw the processed image.
            # SCREEN.fill((50, 0, 0))
            SCREEN.blit(image, (0, 0))

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Increment the frame counter.
            FRAME += 1

            # Restore the original image before the next iteration.
            image = image_copy.copy()

            # Display the current FPS and configured window dimensions.
            pygame.display.set_caption(
                "mirroring_array %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

        return


class Testwave32(unittest.TestCase):
    """
    Test the wave32 method.

    Load an image with an alpha channel and apply the wave effect using
    an angle that increases over time. The angle is converted from degrees
    to radians, and the effect receives an additional parameter of 10.

    Restore the original image after each frame to prevent the wave
    transformation from accumulating. The demonstration stops when ESC
    is pressed or after approximately five seconds.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the animated wave32 demonstration.

        :return: None
        """
        # Load the image and preserve its alpha channel.
        background = pygame.image.load("../Assets/px.png").convert_alpha()

        # Resize the background to match the display dimensions.
        background = pygame.transform.smoothscale(
            background,
            (WIDTH, HEIGHT)
        )

        # Optional pixel-format conversion, retained from the original test.
        # background.convert(32, RLEACCEL)

        # Create the working image that will receive the wave effect.
        image = background.copy()

        # Set the initial window title.
        pygame.display.set_caption("Test wave32")

        # Initialize the frame counter, clock, loop flag, and wave angle.
        frame = 0
        clock = pygame.time.Clock()
        game = True
        angle = 0

        # Record the start time to limit the demonstration to five seconds.
        t = time.time()

        # Animate the wave until ESC is pressed or the time limit is reached.
        while game:

            # Clear the display before drawing the current frame.
            SCREEN.fill((50, 0, 0))

            # Apply the wave effect using the current angle in radians.
            # The second effect parameter is fixed at 10.
            wave32(image, angle * math.pi / 180, 10)

            # Process pending events and inspect keyboard input.
            pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Request termination when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    game = False

            # Draw the image after applying the wave effect.
            SCREEN.blit(image, (0, 0))

            # Present the rendered frame.
            pygame.display.flip()

            # Update the clock's frame-rate measurement.
            clock.tick()

            # Increment the frame counter.
            frame += 1

            # Display the current FPS and display dimensions in the title.
            pygame.display.set_caption(
                "Test wave32 %s fps "
                "(%sx%s)" % (round(clock.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Restore the unmodified background for the next frame.
            image = background.copy()

            # Advance the wave angle by five degrees and wrap at 360 degrees.
            angle += 5
            angle %= 360

            # Stop the demonstration after approximately five seconds.
            if time.time() - t > 5:
                break


class Testsaturation1d(unittest.TestCase):
    """
    Test the saturation1d method.

    Load and resize an image with an alpha channel, then apply the
    saturation operation directly to its pixel buffer.

    The effect receives a saturation parameter of -0.94, a value of 4,
    and an enabled final flag. The resulting image is displayed with an
    FPS counter. Restore the original image after each frame so the effect
    is always applied to the same starting image.

    The demonstration stops when ESC is pressed or after approximately
    five seconds.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the saturation1d demonstration.

        :return: None
        """
        # Load the image and preserve its alpha channel.
        image = pygame.image.load("../Assets/px.png").convert_alpha()

        # Alternative 24-bit image conversion retained for reference.
        # image = pygame.image.load("../Assets/px.png").convert(24)

        # Resize the image to match the display dimensions.
        image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))

        # Preserve the original image for restoring the input each frame.
        image_copy = image.copy()

        # Set the initial window title.
        pygame.display.set_caption("Test saturation1d")

        # Initialize the frame counter, clock, and loop flag.
        frame = 0
        clock = pygame.time.Clock()
        game = True

        # Record the start time for the five-second time limit.
        t = time.time()

        # Run the effect until ESC is pressed or the time limit expires.
        while game:

            # Clear the display using a dark grey background.
            SCREEN.fill((10, 10, 10))

            # Apply the saturation operation directly to the image buffer.
            # The arguments specify the effect parameters used in this test.
            saturation1d(image.get_buffer(), -0.94, 4, True)

            # Alternative call retained for reference:
            # saturation1d(image.get_buffer(), 0.4, False)

            # Process events and check whether ESC has been pressed.
            # pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Request termination when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    game = False

            # Draw the processed image.
            SCREEN.blit(image, (0, 0))

            # Present the rendered frame.
            pygame.display.flip()

            # Update the clock's frame-rate measurement.
            clock.tick()

            # Increment the frame counter.
            frame += 1

            # Display the current FPS and display dimensions in the title.
            pygame.display.set_caption(
                "Test saturation1d %s fps "
                "(%sx%s)" % (round(clock.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Restore the original image before the next iteration.
            image = image_copy.copy()

            # Stop the demonstration after approximately five seconds.
            if time.time() - t > 5:
                break


class Testsaturation1d_cp(unittest.TestCase):
    """
    Test the saturation1d_cp method.

    Load and resize an image with an alpha channel, determine its pixel
    format, and pass its raw buffer to saturation1d_cp.

    Convert the returned buffer into a Pygame surface using BGR for
    three-byte pixels or BGRA for four-byte pixels. Display the result
    with an FPS counter. The demonstration stops when ESC is pressed or
    after approximately five seconds.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the saturation1d_cp demonstration.

        :return: None
        """
        # Alternative 24-bit image conversion retained for reference.
        # image = pygame.image.load("../Assets/px.png").convert(24)

        # Load the image and preserve its alpha channel.
        image = pygame.image.load("../Assets/px.png").convert_alpha()

        # Resize the image to match the display dimensions.
        image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))

        # Preserve the initial image, as in the original test.
        image_copy = image.copy()

        # Set the initial window title.
        pygame.display.set_caption("Test saturation1d_cp")

        # Initialize the frame counter, clock, and loop flag.
        frame = 0
        clock = pygame.time.Clock()
        game = True

        # Record the start time for the five-second time limit.
        t = time.time()

        # Determine the number of bytes per pixel.
        bytesize = image.get_bytesize()

        # Check whether the surface has the SRCALPHA flag.
        has_alpha = image.get_flags() & pygame.SRCALPHA

        # Run the effect until ESC is pressed or the time limit expires.
        while game:

            # Process events and check whether ESC has been pressed.
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Request termination when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    game = False

            # Clear the display using a dark red background.
            SCREEN.fill((80, 10, 10))

            # Apply the saturation operation to the input pixel buffer.
            # The function returns the processed pixel data.
            new_buffer = saturation1d_cp(
                image.get_buffer(),
                0.9,
                bytesize,
                has_alpha
            )

            # Create a Pygame surface from the returned pixel buffer.
            # Select the buffer format according to the bytes per pixel.
            image_cp = pygame.image.frombuffer(
                new_buffer,
                (WIDTH, HEIGHT),
                'BGR' if bytesize == 3 else 'BGRA'
            )

            # Draw the processed surface.
            SCREEN.blit(image_cp, (0, 0))

            # Present the rendered frame.
            pygame.display.flip()

            # Update the clock's frame-rate measurement.
            clock.tick()

            # Increment the frame counter.
            frame += 1

            # Display the current FPS and display dimensions in the title.
            pygame.display.set_caption(
                "Test saturation1d_cp %s fps "
                "(%sx%s)" % (round(clock.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Stop the demonstration after approximately five seconds.
            if time.time() - t > 5:
                break


class Testsharpen32(unittest.TestCase):
    """
    Test the sharpen method using a 32-bit image.

    Load and resize an image with an alpha channel, then apply the
    sharpening operation directly to the image surface.

    Display the sharpened image with an FPS counter and restore the
    original image after each frame. The demonstration stops when ESC
    is pressed or after approximately five seconds.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the sharpen32 demonstration.

        :return: None
        """
        # Alternative image conversions retained for reference.
        # image = pygame.image.load("../Assets/px.png").convert(24)
        # image = pygame.image.load("../Assets/px.png").convert()

        # Load the image and preserve its alpha channel.
        image = pygame.image.load("../Assets/px.png").convert_alpha()

        # Resize the image to match the display dimensions.
        image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))

        # Preserve the original image for restoring the input each frame.
        image_copy = image.copy()

        # Set the initial window title.
        pygame.display.set_caption("Test sharpen")

        # Initialize the frame counter, clock, and loop flag.
        frame = 0
        clock = pygame.time.Clock()
        game = True

        # Record the start time for the five-second time limit.
        t = time.time()

        # Run the effect until ESC is pressed or the time limit expires.
        while game:

            # Clear the display using a dark grey background.
            SCREEN.fill((10, 10, 10))

            # Apply the sharpening operation to the image.
            sharpen(image)

            # Process pending events and inspect keyboard input.
            # pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Request termination when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    game = False

            # Draw the sharpened image.
            SCREEN.blit(image, (0, 0))

            # Present the rendered frame.
            pygame.display.flip()

            # Update the clock's frame-rate measurement.
            clock.tick()

            # Increment the frame counter.
            frame += 1

            # Display the current FPS and display dimensions in the title.
            pygame.display.set_caption(
                "Test sharpen32 %s fps "
                "(%sx%s)" % (round(clock.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Restore the original image before the next iteration.
            image = image_copy.copy()

            # Stop the demonstration after approximately five seconds.
            if time.time() - t > 5:
                break


class Testdithering_atkinson1d(unittest.TestCase):
    """
    Test the dithering_atkinson1d method.

    Load and resize an image using a 24-bit pixel format, then apply
    Atkinson dithering directly to its raw pixel buffer.

    Display the processed image with an FPS counter. Restore the original
    image after each frame so that every iteration begins with the same
    input.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        # Alternative image loading with an alpha channel retained for
        # reference. The active test uses a 24-bit surface instead.
        # image = pygame.image.load('../Assets/px.png').convert_alpha()

        # Load the image and convert it to a 24-bit pixel format.
        image = pygame.image.load('../Assets/px.png').convert(24)

        # Resize the image to the dimensions expected by the effect.
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original image for restoring the input each frame.
        image_copy = image.copy()

        # Initialize the frame counter, frame-rate clock, loop flag,
        # and history of measured FPS values.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Set the initial window title.
        pygame.display.set_caption("dithering_atkinson1d testing")

        # Continue processing frames until ESC is pressed.
        while GAME:

            # Process pending events and inspect keyboard input.
            pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply Atkinson dithering directly to the image buffer.
            # Pass the image dimensions and disable the final option.
            dithering_atkinson1d(
                800,
                600,
                image.get_buffer(),
                False
            )

            # Clear the display using a dark red background.
            SCREEN.fill((50, 0, 0))

            # Draw the dithered image.
            SCREEN.blit(image, (0, 0))

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Increment the frame counter.
            FRAME += 1

            # Restore the original image before the next iteration.
            image = image_copy.copy()

            # Display the current FPS and configured window dimensions.
            pygame.display.set_caption(
                "dithering_atkinson1d %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

        return


class Testpixelation(unittest.TestCase):
    """
    Test the pixelation method.

    Load and resize an image with an alpha channel, then apply the
    pixelation effect to the image on each frame.

    Display the processed image with an FPS counter. Restore the original
    image after each frame so that the effect is applied to the same input
    every time.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        # Load the image and preserve its alpha channel.
        image = pygame.image.load('../Assets/px.png').convert_alpha()

        # Alternative 24-bit image conversion retained for reference.
        # image = pygame.image.load('../Assets/px.png').convert(24)

        # Resize the image to the dimensions used by the test.
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original image for restoring the input each frame.
        image_copy = image.copy()

        # Initialize the frame counter, frame-rate clock, loop flag,
        # and history of measured FPS values.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Set the initial window title.
        pygame.display.set_caption("pixelation testing")

        # Continue processing frames until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the pixelation effect and retain the returned surface.
            image = pixelation(image)

            # Clear the display using a dark red background.
            SCREEN.fill((50, 0, 0))

            # Draw the processed image.
            SCREEN.blit(image, (0, 0))

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Increment the frame counter.
            FRAME += 1

            # Restore the original image before the next iteration.
            image = image_copy.copy()

            # Display the current FPS and configured window dimensions.
            pygame.display.set_caption(
                "pixelation %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

        return


class Testblend1d(unittest.TestCase):
    """
    Test the blend1d method.

    Load two 24-bit images, resize them to the same dimensions, and
    generate a blend transition using their raw pixel buffers.

    The blending percentage increases from 0 to 100 and then decreases
    back to 0, creating a continuous transition between the source and
    destination images.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the blend1d transition demonstration.

        :return: None
        """

        # Load the source image and convert it to a 24-bit pixel format.
        BACKGROUND = pygame.image.load(
            "../Assets/background.jpg"
        ).convert(24)

        # Resize the source image to the display dimensions.
        BACKGROUND = pygame.transform.smoothscale(
            BACKGROUND,
            (WIDTH, HEIGHT)
        )

        # Load the destination image and convert it to a 24-bit pixel format.
        DESTINATION = pygame.image.load(
            "../Assets/Aliens.jpg"
        ).convert(24)

        # Resize the destination image to match the source.
        DESTINATION = pygame.transform.smoothscale(
            DESTINATION,
            (WIDTH, HEIGHT)
        )

        # Verify that both images have identical dimensions.
        assert BACKGROUND.get_size() == DESTINATION.get_size()

        # Set the initial window title.
        pygame.display.set_caption("demo blend inplace")

        # Initialize the frame counter, clock, loop flag, and blend percentage.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        VALUE = 0

        # Set the percentage increment for the transition.
        V = +0.2

        # Run the transition until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Blend the source and destination pixel buffers.
            # VALUE controls the blend percentage.
            # The RGB(X) mode and 24-bit format are used for this test.
            transition = blend1d(
                800,
                600,
                source=BACKGROUND.get_buffer(),
                destination=DESTINATION.get_buffer(),
                percentage=VALUE,
                modes='RGB(X)',
                format_32=False
            )

            # Draw the resulting transition surface.
            SCREEN.blit(transition, (0, 0))

            # Present the rendered frame.
            pygame.display.flip()

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Increment the frame counter.
            FRAME += 1

            # Display the current blend percentage, FPS, and display dimensions.
            pygame.display.set_caption(
                "Demo blend effect/transition %s percent; %s fps"
                "(%sx%s)" % (
                    round(VALUE, 2),
                    round(CLOCK.get_fps(), 2),
                    WIDTH,
                    HEIGHT
                )
            )

            # Advance the blend percentage.
            VALUE += V

            # Reverse direction at 100 percent.
            if VALUE >= 100:
                VALUE = 100
                V = -0.2

            # Reverse direction at 0 percent.
            if VALUE <= 0:
                VALUE = 0
                V = 0.2


class Testblend_inplace(unittest.TestCase):
    """
    Test the blend_inplace method.

    Load two 24-bit images and resize them to identical dimensions.
    Blend the background into the destination surface in place.

    The blending percentage increases from 0 to 100 and then decreases
    back to 0. A copy of the original destination is restored after each
    frame so that the transition does not accumulate changes.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the blend_inplace transition demonstration.

        :return: None
        """
        # Load the source image and convert it to a 24-bit pixel format.
        BACKGROUND = pygame.image.load(
            "../Assets/background.jpg"
        ).convert(24)

        # Resize the source image to the display dimensions.
        BACKGROUND = pygame.transform.smoothscale(
            BACKGROUND,
            (WIDTH, HEIGHT)
        )

        # Load the destination image and convert it to a 24-bit pixel format.
        DESTINATION = pygame.image.load(
            "../Assets/Aliens.jpg"
        ).convert(24)

        # Resize the destination image to match the source.
        DESTINATION = pygame.transform.smoothscale(
            DESTINATION,
            (WIDTH, HEIGHT)
        )

        # Verify that both images have identical dimensions.
        assert BACKGROUND.get_size() == DESTINATION.get_size()

        # Preserve the original destination for restoring it each frame.
        DESTINATION_CP = DESTINATION.copy()

        # Set the initial window title.
        pygame.display.set_caption("demo blend_inplace")

        # Initialize the frame counter, clock, loop flag, and blend percentage.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        VALUE = 0

        # Set the percentage increment for the transition.
        V = +0.2

        # Run the transition until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Blend the background into the destination surface in place.
            blend_inplace(
                DESTINATION,
                BACKGROUND,
                percentage=VALUE
            )

            # Draw the blended destination image.
            SCREEN.blit(DESTINATION, (0, 0))

            # Present the rendered frame.
            pygame.display.flip()

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Increment the frame counter.
            FRAME += 1

            # Display the current blend percentage, FPS, and display dimensions.
            pygame.display.set_caption(
                "Demo blend_inplace %s percent; %s fps"
                "(%sx%s)" % (
                    round(VALUE, 2),
                    round(CLOCK.get_fps(), 2),
                    WIDTH,
                    HEIGHT
                )
            )

            # Advance the blend percentage.
            VALUE += V

            # Reverse direction at 100 percent.
            if VALUE >= 100:
                VALUE = 100
                V = -0.2

            # Reverse direction at 0 percent.
            if VALUE <= 0:
                VALUE = 0
                V = 0.2

            # Restore the original destination for the next frame.
            DESTINATION = DESTINATION_CP.copy()


class Testarea24_c(unittest.TestCase):
    """
    Test the area24_c light-rendering effect.

    Load an RGB background image and a separate image containing an alpha
    mask for a radial light. Track mouse movement and pass the mouse
    coordinates, background pixels, and light alpha data to
    render_light_effect24.

    Display the returned light surface at a position calculated from the
    mouse coordinates and the light dimensions. The FPS counter and window
    title are updated continuously.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the interactive area24_c lighting demonstration.

        :return: None
        """
        # Load the background image and convert it to a display-compatible
        # surface without an alpha channel.
        background = pygame.image.load(
            '../Assets/Aliens.jpg'
        ).convert()

        # Disable per-surface alpha blending.
        background.set_alpha(None)

        # Resize the background to the dimensions used by this demonstration.
        background = pygame.transform.smoothscale(
            background,
            (800, 800)
        )

        # Obtain a three-dimensional RGB pixel view of the background.
        # The returned array shares pixel memory with the Pygame surface.
        background_rgb = pygame.surfarray.pixels3d(background)

        # Set the initial window title.
        pygame.display.set_caption("demo area24_c")

        # Load the radial light image and preserve its alpha channel.
        light = pygame.image.load(
            '../Assets/Radial8.png'
        ).convert_alpha()

        # Resize the light mask to 400 x 400 pixels.
        light = pygame.transform.smoothscale(light, (400, 400))

        # Retrieve the light dimensions.
        lw, lh = light.get_size()

        # Calculate the half-width and half-height for centering the light
        # around the mouse position.
        lw2, lh2 = lw >> 1, lh >> 1

        # Obtain a view of the light's alpha channel.
        # This array shares memory with the light surface.
        lalpha = pygame.surfarray.pixels_alpha(light)

        # Define the RGB tint used by the light effect as normalized floats.
        c = numpy.array(
            [128.0 / 255.0, 128.0 / 255.0, 200.0 / 255.0],
            numpy.float32
        )

        # Initialize the mouse position, frame counter, clock, loop flag,
        # and FPS history.
        MOUSE_POS = [0, 0]
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Run the lighting effect until ESC is pressed.
        while GAME:

            # Process pending events and update the mouse position whenever
            # the mouse moves.
            pygame.event.pump()
            for event in pygame.event.get():
                if event.type == pygame.MOUSEMOTION:
                    MOUSE_POS = event.pos

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Render the light effect using the current mouse position,
            # RGB background pixels, and light alpha mask.
            lit_surface, sw, sh = render_light_effect24(
                MOUSE_POS[0],
                MOUSE_POS[1],
                background_rgb,
                lalpha,
                intensity=5,
                color=c,
                smooth=False,
                saturation=False,
                sat_value=0.2,
                bloom=False,
                threshold=64,
                heat=False,
                frequency=1
            )

            # Calculate the horizontal placement of the returned light surface.
            # Keep the left edge at zero when the returned surface is narrower
            # than the light and the mouse is close to the left edge.
            if sw < lw and MOUSE_POS[0] <= lw - lw2:
                xx = 0
            else:
                xx = MOUSE_POS[0] - lw2

            # Calculate the vertical placement of the returned light surface.
            # Keep the top edge at zero when the returned surface is shorter
            # than the light and the mouse is close to the top edge.
            if sh < lh and MOUSE_POS[1] <= lh - lh2:
                yy = 0
            else:
                yy = MOUSE_POS[1] - lh2

            # Clear the display to black before drawing the light surface.
            SCREEN.fill((0, 0, 0))

            # Draw the rendered light effect at the calculated position.
            SCREEN.blit(lit_surface, (xx, yy))

            # Alternative additive blending retained for reference:
            # SCREEN.blit(
            #     lit_surface,
            #     (xx, yy),
            #     special_flags=pygame.BLEND_RGBA_ADD
            # )

            # Limit the clock to the requested maximum frame rate.
            CLOCK.tick(2000)

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Increment the frame counter.
            FRAME += 1

            # Display the current FPS and configured window dimensions.
            pygame.display.set_caption(
                "Test area24_c %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )


class Testshader_bloom_fast1(unittest.TestCase):
    """
    Test the shader_bloom_fast1 method.

    Load a background image and an alpha-mask image, then convert the mask
    into a binary mask for the bloom effect.

    Apply the bloom effect to the background using the prepared mask.
    Display the processed image with an FPS counter and restore the original
    image after each frame.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the shader_bloom_fast1 demonstration.

        :return: None
        """
        # Load the background image.
        # Exit the process if the file cannot be loaded.
        try:
            image = pygame.image.load('../Assets/Aliens.jpg').convert()
        except Exception:
            sys.exit()

        # Resize the background to 800 x 600 pixels.
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original background for restoring it after each frame.
        image_cp = image.copy()

        # Load the alpha-mask image.
        # Exit the process if the file cannot be loaded.
        try:
            mask = pygame.image.load('../Assets/alpha.png').convert_alpha()
        except Exception:
            sys.exit()

        # Resize the mask to match the background dimensions.
        mask = pygame.transform.smoothscale(mask, (800, 600))

        # Extract the alpha channel as a NumPy view of the mask surface.
        mask_array = pygame.surfarray.pixels_alpha(mask)

        # Convert the alpha data into a binary mask for the bloom operation.
        mask_array = binary_mask(mask_array)

        # Set the initial window title.
        pygame.display.set_caption("demo shader_bloom_fast1")

        # Initialize the frame counter, clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Continue processing frames until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the bloom effect using the prepared binary mask.
            shader_bloom_fast1(image, mask_=mask_array)

            # Clear the display to black.
            SCREEN.fill((0, 0, 0))

            # Draw the processed background.
            SCREEN.blit(image, (0, 0))

            # Update the clock with a high maximum frame-rate limit.
            CLOCK.tick(2000)

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Increment the frame counter.
            FRAME += 1

            # Display the current FPS and configured display dimensions.
            pygame.display.set_caption(
                "Test shader_bloom_fast1 %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Restore the original background before the next iteration.
            image = image_cp.copy()


class Testswirl32(unittest.TestCase):
    """
    Test the swirl method.

    Load and resize an image with an alpha channel, then apply the swirl
    effect using the current frame number and high-precision processing.

    Display the transformed image with an FPS counter and restore the
    original image after each frame to prevent the effect from accumulating.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the animated swirl demonstration.

        :return: None
        """
        # Load the image and preserve its alpha channel.
        image = pygame.image.load('../Assets/px.png').convert_alpha()

        # Resize the image to 800 x 600 pixels.
        image = pygame.transform.smoothscale(image, (800, 600))

        # Preserve the original image for restoring the input each frame.
        image_cp = image.copy()

        # Set the initial window title.
        pygame.display.set_caption("demo swirl")

        # Initialize the frame counter, clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Continue processing frames until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the swirl effect using the frame counter.
            # Enable the precision option for this test.
            swirl(image, FRAME, precision=True)

            # Clear the display to a dark blue background.
            SCREEN.fill((10, 10, 50))

            # Draw the transformed image.
            SCREEN.blit(image, (0, 0))

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Increment the frame counter to animate the swirl effect.
            FRAME += 1

            # Display the current FPS and configured display dimensions.
            pygame.display.set_caption(
                "Test swirl %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Restore the original image before the next iteration.
            image = image_cp.copy()


class Testbrightness1d_copy(unittest.TestCase):
    """
    Test the brightness1d_copy method.

    Load and resize an image with an alpha channel, then process its raw
    pixel buffer using brightness1d_copy.

    Convert the returned BGRA buffer into a Pygame surface and display it
    with an FPS counter. Restore the original image after each frame so
    that each iteration starts with the same input.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the brightness1d_copy demonstration.

        :return: None
        """
        # Load the image and preserve its alpha channel.
        background = pygame.image.load('../Assets/px.png').convert_alpha()

        # Resize the image to 800 x 600 pixels.
        background = pygame.transform.smoothscale(background, (800, 600))

        # Preserve the original image for restoring the input each frame.
        background_cp = background.copy()

        # Set the initial window title.
        pygame.display.set_caption("demo brightness1d_copy")

        # Initialize the frame counter, clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Continue processing frames until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Adjust brightness by processing the image's raw pixel buffer.
            # Pass the brightness adjustment, bytes per pixel, and alpha flag.
            array_bck = brightness1d_copy(
                background.get_buffer(),
                0.1,
                background.get_bytesize(),
                True
            )

            # Create a Pygame surface from the returned BGRA pixel buffer.
            background = pygame.image.frombuffer(
                array_bck,
                (800, 600),
                'BGRA'
            )

            # Clear the display to a dark blue background.
            SCREEN.fill((10, 10, 50))

            # Draw the processed image.
            SCREEN.blit(background, (0, 0))

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Increment the frame counter.
            FRAME += 1

            # Display the current FPS and configured display dimensions.
            pygame.display.set_caption(
                "Test brightness1d_copy %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Restore the original image before the next iteration.
            # background.blit(background_cp, (0, 0))
            background = background_cp.copy()


class Testbrightness_copy(unittest.TestCase):
    """
    Test the brightness_copy method.

    Load and resize an image without an alpha channel, then create a
    brightness-adjusted surface using brightness_copy.

    Display the returned surface with an FPS counter. Restore the original
    image after each frame to prevent brightness changes from accumulating.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the brightness_copy demonstration.

        :return: None
        """
        # Load the image and convert it to a 24-bit-compatible surface.
        background = pygame.image.load('../Assets/px.png').convert()
        # background = pygame.image.load('../Assets/px.png').convert_alpha()

        # Resize the image to 800 x 600 pixels.
        background = pygame.transform.smoothscale(background, (800, 600))

        # Preserve the original image for restoring it after each frame.
        background_cp = background.copy()

        # Set the initial window title.
        pygame.display.set_caption("demo brightness_copy")

        # Initialize the frame counter, clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Continue processing frames until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            # pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Create a new surface with the specified brightness adjustment.
            background = brightness_copy(background, 0.5).convert()

            # Clear the display to a dark blue background.
            SCREEN.fill((10, 10, 50))

            # Draw the brightness-adjusted image.
            SCREEN.blit(background, (0, 0))

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Increment the frame counter.
            FRAME += 1

            # Display the current FPS and configured display dimensions.
            pygame.display.set_caption(
                "Test brightness_copy %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Restore the original pixels before the next iteration.
            background.blit(background_cp, (0, 0))


class Testbrightness1d(unittest.TestCase):
    """
    Test the brightness1d method.

    Load and resize an image with an alpha channel, then adjust its
    brightness directly through the image's raw pixel buffer.

    Display the modified image with an FPS counter and restore the original
    image after each frame so that every iteration starts with the same input.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the brightness1d demonstration.

        :return: None
        """
        # Load the image and preserve its alpha channel.
        background = pygame.image.load('../Assets/px.png').convert_alpha()

        # Resize the image to 800 x 600 pixels.
        background = pygame.transform.smoothscale(background, (800, 600))

        # Preserve the original image for restoring it after each frame.
        background_cp = background.copy()

        # Set the initial window title.
        pygame.display.set_caption("demo brightness1d")

        # Initialize the frame counter, clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Continue processing frames until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            # pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Adjust brightness directly in the image's pixel buffer.
            # The arguments specify the adjustment, pixel format, and alpha flag.
            brightness1d(background.get_buffer(), 0.2, 4, True)

            # Clear the display to a dark blue background.
            SCREEN.fill((10, 10, 50))

            # Draw the modified image.
            SCREEN.blit(background, (0, 0))

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Increment the frame counter.
            FRAME += 1

            # Display the current FPS and configured display dimensions.
            pygame.display.set_caption(
                "Test brightness1d %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Restore the original image before the next iteration.
            # background.blit(background_cp, (0, 0))
            background = background_cp.copy()


class Testwave_static(unittest.TestCase):
    """
    Test the wave_static method.

    Load and resize an RGB image, then apply a static wave transformation
    using the original image's pixel array as the source.

    The angle changes with the frame counter, animating the wave effect.
    Display the transformed image with an FPS counter.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the animated wave_static demonstration.

        :return: None
        """
        # Load the image and convert it to a surface without per-pixel alpha.
        background = pygame.image.load('../Assets/px.png').convert()

        # Resize the image to 800 x 600 pixels.
        background = pygame.transform.smoothscale(background, (800, 600))

        # Preserve the original image for use as the wave source.
        background_cp = background.copy()

        # Set the initial window title.
        pygame.display.set_caption("demo wave_static")

        # Initialize the frame counter, clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Continue processing frames until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            # pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the wave effect using the original image's RGB pixel view.
            # FRAME controls the angle in radians, and 5 is the effect parameter.
            wave_static(
                background,
                pixels3d(background_cp),
                FRAME * math.pi / 180,
                5
            )

            # Draw the transformed image.
            SCREEN.blit(background, (0, 0))

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Increment the frame counter to animate the wave angle.
            FRAME += 1

            # Display the current FPS and configured display dimensions.
            pygame.display.set_caption(
                "Test wave_static %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Restore the background if you want each frame to start
            # from the original image:
            # background = background_cp.copy()


class Testalpha_blending(unittest.TestCase):
    """
    Test the alpha_blending method.

    Load two images with alpha channels, resize them to matching dimensions,
    and blend them using a preallocated NumPy buffer.

    Display the returned blended surface with an FPS counter.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the alpha_blending demonstration.

        :return: None
        """
        # Load the source image and preserve its alpha channel.
        source = pygame.image.load('../Assets/px.png').convert_alpha()

        # Resize the source image to 800 x 600 pixels.
        source = pygame.transform.smoothscale(source, (800, 600))

        # Set the initial window title.
        pygame.display.set_caption("demo alpha_blending")

        # Load the destination image.
        # Exit the process if the image cannot be loaded.
        try:
            destination = pygame.image.load(
                '../Assets/teslaColor03_m.png'
            ).convert_alpha()
        except Exception:
            sys.exit()

        # Resize the destination image to match the source dimensions.
        destination = pygame.transform.smoothscale(
            destination,
            (800, 600)
        )

        # Initialize the frame counter, clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Preallocate a contiguous buffer for 800 x 600 RGBA pixels.
        # Four uint8 values are reserved for each pixel.
        tmp = numpy.empty(
            800 * 600 * 4,
            dtype=numpy.uint8,
            order='C'
        )

        # Continue processing frames until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            # pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Blend the source and destination images using the reusable
            # temporary buffer.
            new_image = alpha_blending(source, destination, tmp)

            # Clear the display to a dark blue background.
            SCREEN.fill((10, 10, 50))

            # Draw the blended image.
            SCREEN.blit(new_image, (0, 0))

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Increment the frame counter.
            FRAME += 1

            # Display the current FPS and configured display dimensions.
            pygame.display.set_caption(
                "Test alpha_blending %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )


class Testalpha_blending_inplace(unittest.TestCase):
    """
    Test the alpha_blending_inplace method.

    Load a source image and a destination image, both with alpha channels,
    and resize them to 800 x 600 pixels.

    Apply alpha blending directly to the destination surface, display the
    result, and restore the original destination image after each frame.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the alpha_blending_inplace demonstration.

        :return: None
        """
        # Load the source image and preserve its alpha channel.
        source = pygame.image.load('../Assets/px.png').convert_alpha()

        # Resize the source image to 800 x 600 pixels.
        source = pygame.transform.smoothscale(source, (800, 600))

        # Set the initial window title.
        pygame.display.set_caption("demo alpha_blending_inplace")

        # Load the destination image.
        # Exit the process if the image cannot be loaded.
        try:
            destination = pygame.image.load(
                '../Assets/teslaColor03_m.png'
            ).convert_alpha()
        except Exception:
            sys.exit()

        # Resize the destination image to match the source dimensions.
        destination = pygame.transform.smoothscale(
            destination,
            (800, 600)
        )

        # Preserve the original destination for restoring it each frame.
        destination_cp = destination.copy()

        # Initialize the frame counter, clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Continue processing frames until ESC is pressed.
        while GAME:

            # Process queued events and check for the exit key.
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Blend the source image into the destination surface in place.
            alpha_blending_inplace(source, destination)

            # Clear the display to a dark blue background.
            SCREEN.fill((10, 10, 50))

            # Display the blended destination image.
            SCREEN.blit(destination, (0, 0))

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Increment the frame counter.
            FRAME += 1

            # Display the current FPS and configured display dimensions.
            pygame.display.set_caption(
                "Test alpha_blending_inplace %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Restore the original destination before the next blend.
            destination = destination_cp.copy()


class Testzoom_inplace(unittest.TestCase):
    """
    Test the zoom_inplace method.

    Load a background image and apply an in-place zoom operation centered
    at (250, 250), using a zoom factor of 0.9.

    Display the modified image and restore the source periodically to
    prevent the in-place transformation from accumulating indefinitely.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the zoom_inplace demonstration.

        :return: None
        """
        # Load the source image and convert it to a 32-bit surface.
        source = pygame.image.load(
            '../Assets/background.jpg'
        ).convert(32)

        # Resize the source image to 800 x 600 pixels.
        source = pygame.transform.smoothscale(source, (800, 600))

        # Keep a separate copy for periodically restoring the source.
        other = pygame.image.load(
            '../Assets/background.jpg'
        ).convert(32)
        other = pygame.transform.smoothscale(other, (800, 600))

        # Set the initial window title.
        pygame.display.set_caption("demo zoom_inplace")

        # Initialize the frame counter, clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Continue processing frames until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply an in-place zoom centered at (250, 250).
            # The zoom factor is 0.9.
            zoom_inplace(source, 250, 250, 0.9)

            # Draw the modified image.
            SCREEN.blit(source, (0, 0))

            # Limit the frame rate to approximately 2 FPS.
            CLOCK.tick(2)

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Increment the frame counter.
            FRAME += 1

            # Display the current FPS and configured display dimensions.
            pygame.display.set_caption(
                "Test zoom_inplace %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Restore the original image every 51 frames.
            # This limits cumulative changes caused by the in-place effect.
            if FRAME > 50:
                source = other.copy()
                FRAME = 0


class Testzoom(unittest.TestCase):
    """
    Test the zoom method.

    Load a source image and repeatedly call zoom with a changing zoom factor.
    The zoom center remains fixed at (400, 300), while the factor changes
    according to the current frame number.

    Display the returned surface with an FPS counter.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the zoom demonstration.

        :return: None
        """
        # Load the source image and convert it to a 32-bit surface.
        source = pygame.image.load('../Assets/px.png').convert(32)

        # Resize the source image to 800 x 600 pixels.
        source = pygame.transform.smoothscale(source, (800, 600))

        # Set the initial window title.
        pygame.display.set_caption("demo zoom")

        # Initialize the frame counter, clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Continue processing frames until ESC is pressed.
        while GAME:

            # Process queued events and check for the exit key.
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Calculate a zoom factor that changes with the frame counter.
            z = 0.9999 - ((FRAME % 255) / 255.0)

            # Apply the zoom effect around the center of the image.
            # zoom() returns the resulting surface.
            surf = zoom(source, 400, 300, z)

            # Clear the background if the source has per-pixel alpha.
            if source.get_flags() & pygame.SRCALPHA:
                SCREEN.fill((10, 10, 50))

            # Display the zoomed image.
            SCREEN.blit(surf, (0, 0))

            # Update the clock's frame-rate measurement.
            CLOCK.tick()

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Advance the animation to the next zoom factor.
            FRAME += 1

            # Display the current FPS and configured display dimensions.
            pygame.display.set_caption(
                "Test zoom %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )


class Testbloom_effect_array24_c2(unittest.TestCase):
    """
    Test the bloom_effect_array24_c2 method.

    Load a 24-bit RGB source image and an alpha-mask image, then resize
    both to the required dimensions.

    Apply the bloom effect using the source image, the configured effect
    parameters, and the mask. Display the processed result and restore the
    original source before the next frame.

    Press ESC to exit the test.
    """

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """
        Run the bloom_effect_array24_c2 demonstration.

        :return: None
        """
        # Load the source image and convert it to a 24-bit surface.
        source = pygame.image.load('../Assets/px.png').convert(24)

        # Resize the source image to 800 x 600 pixels.
        source = pygame.transform.smoothscale(source, (800, 600))

        # Preserve the original image for restoring it after each frame.
        source_cp = source.copy()

        # Set the initial window title.
        pygame.display.set_caption("demo bloom_effect_array24_c2")

        # Load the alpha-mask image.
        # Exit the process if the mask cannot be loaded.
        try:
            mask = pygame.image.load(
                '../Assets/alpha.png'
            ).convert_alpha()
        except Exception:
            sys.exit()

        # Resize the mask to match the source image dimensions.
        mask = pygame.transform.smoothscale(mask, (800, 600))

        # An alternative would be to normalize the alpha values to [0, 1]
        # and convert the resulting array to float32:
        # mask = numpy.asarray(
        #     pygame.surfarray.pixels_alpha(mask) / 255.0,
        #     dtype=numpy.float32
        # )

        # Initialize the frame counter, clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Continue processing frames until ESC is pressed.
        while GAME:

            # Process pending events and check for the exit key.
            pygame.event.pump()
            for _ in pygame.event.get():

                # Read the current keyboard state.
                keys = pygame.key.get_pressed()

                # Stop the loop when ESC is pressed.
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the bloom effect.
            # Arguments: source surface, effect parameters, mask, and flag.
            source = bloom_effect_array24_c2(
                source,
                25,
                1,
                mask,
                True
            )

            # Clear the display to a dark blue background.
            SCREEN.fill((10, 10, 50))

            # Display the processed source image.
            SCREEN.blit(source, (0, 0))

            # Update the clock with a high maximum frame-rate limit.
            CLOCK.tick(2000)

            # Retrieve the current FPS value and update the FPS history.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Increment the frame counter.
            FRAME += 1

            # Display the current FPS and configured display dimensions.
            pygame.display.set_caption(
                "Test bloom_effect_array24_c2 %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Restore the original source before the next iteration.
            source = source_cp.copy()


class Testblur1d_cp(unittest.TestCase):
    """Test the blur1d_cp buffer-based blur function."""

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Load an RGBA image, apply the blur, and display the result."""

        # Load an image with an alpha channel and resize it to the display size.
        source = pygame.image.load('../Assets/px.png').convert_alpha()
        source = pygame.transform.smoothscale(source, (800, 600))

        # Keep an unmodified copy so each frame starts from the original image.
        source_cp = source.copy()

        pygame.display.set_caption("demo blur1d_cp")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        while GAME:
            # Process pending events and check whether the user wants to exit.
            pygame.event.pump()
            for event in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply one blur pass to the source pixel buffer.
            # The format_32 flag indicates that the function should process
            # the image as a 32-bit buffer.
            arr = blur1d_cp(
                source.get_buffer(),
                800, 600,
                npass=1,
                format_32=True
            )

            # Interpret the returned buffer as BGRA pixels.
            # This assumes the function returns bytes in BGRA channel order.
            source = pygame.image.frombuffer(arr, (800, 600), 'BGRA')

            # Clear the display and draw the processed image.
            SCREEN.fill((10, 10, 50))
            SCREEN.blit(source, (0, 0))

            # Update the FPS measurement and render the FPS overlay.
            CLOCK.tick(2000)
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()

            FRAME += 1

            # Show the current FPS and display dimensions in the title bar.
            pygame.display.set_caption(
                "Test blur1d_cp %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Restore the original image before processing the next frame.
            source = source_cp.copy()


class Testchromatic(unittest.TestCase):
    """Test the chromatic aberration effect."""

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Apply the chromatic effect to an RGB image and display it."""

        # Load an image without an alpha channel and resize it.
        source = pygame.image.load('../Assets/px.png').convert(24)
        source = pygame.transform.smoothscale(source, (800, 600))

        # Preserve the original pixels to avoid cumulative image changes.
        source_cp = source.copy()

        pygame.display.set_caption("demo chromatic")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        while GAME:
            # Handle keyboard events.
            pygame.event.pump()
            for event in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the chromatic effect using the specified center,
            # scale-like parameter, and effect strength.
            source = chromatic(
                source,
                100,
                300,
                0.9999999,
                fx=0.008
            )

            # Display the processed image.
            SCREEN.fill((10, 10, 50))
            SCREEN.blit(source, (0, 0))

            # Limit the frame rate and update the FPS overlay.
            CLOCK.tick(2000)
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()

            FRAME += 1

            # Update the window title with the measured frame rate.
            pygame.display.set_caption(
                "Test chromatic %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Start the next iteration with the original image.
            source = source_cp.copy()


class Testdithering1D_atkinson_c(unittest.TestCase):
    """Test the one-dimensional Atkinson dithering function."""

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Apply Atkinson dithering in place and display the result."""

        # Load a 24-bit RGB image and resize it to 800x600.
        source = pygame.image.load('../Assets/px.png').convert(24)
        source = pygame.transform.smoothscale(source, (800, 600))

        pygame.display.set_caption("demo dithering1D_atkinson_c")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        while GAME:
            # Poll events and exit when Escape is pressed.
            pygame.event.pump()
            for event in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Process the source image buffer in place.
            # The final False argument is preserved from the original test.
            dithering_atkinson1d(
                800,
                600,
                source.get_buffer(),
                False
            )

            # Draw the dithered image.
            SCREEN.fill((10, 10, 50))
            SCREEN.blit(source, (0, 0))

            # Measure performance and display the FPS overlay.
            CLOCK.tick(2000)
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()

            FRAME += 1

            # Update the title bar with the current FPS.
            pygame.display.set_caption(
                "Test dithering1D_atkinson_c %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

            # The source is not restored here. If the function modifies
            # the buffer in place, dithering may accumulate across frames.


class Testyiq_2_rgb(unittest.TestCase):
    """Test conversion from RGB to YIQ and back to RGB."""

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Convert a sample RGB colour to YIQ and then back to RGB."""

        pygame.display.set_caption("demo yiq_2_rgb")

        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        while GAME:
            # Process events and allow the user to close the test.
            pygame.event.pump()
            for event in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Convert the sample colour to YIQ components.
            y, i, q = rgb_2_yiq(255, 128, 64)

            # Convert those components back to RGB.
            r, g, b = yiq_2_rgb(y, i, q)

            # Print the round-trip result.
            # Printing on every frame can significantly affect FPS.
            print(r, g, b)

            # Alternative colour-space conversion experiments:
            # h, s, l = _rgb_to_hsl(255, 128, 64)
            # r, g, b = _hsl_to_rgb(h / 360.0, s / 100.0, l / 100.0)
            #
            # h, s, v = _rgb_to_hsv(255, 128, 64)
            # r, g, b = _hsv_to_rgb(h / 360.0, s / 100.0, v / 100.0)

            # Clear the display. No image is drawn in this test.
            SCREEN.fill((10, 10, 50))

            # Update the FPS measurement and render the display.
            CLOCK.tick(2000)
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()

            # Display the current performance in the title bar.
            pygame.display.set_caption(
                "Test yiq_2_rgb %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )


class TestRGB_TO_YIQ_I0_inplace(unittest.TestCase):
    """Test in-place RGB-to-YIQ channel processing."""

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Apply the selected YIQ channel operation and display the image."""

        # Load a 24-bit image and resize it to the display dimensions.
        source = pygame.image.load('../Assets/px.png').convert(24)
        source = pygame.transform.smoothscale(source, (800, 600))

        # Preserve the unmodified image for the next iteration.
        source_cp = source.copy()

        pygame.display.set_caption("demo RGB_TO_YIQ_I0_inplace")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        while GAME:
            # Handle user input.
            pygame.event.pump()
            for event in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Alternative individual-channel operations:
            # RGB_TO_YIQ_I0_inplace(source)
            # RGB_TO_YIQ_Q0_inplace(source)
            # RGB_TO_YIQ_Y0_inplace(source)

            # Apply the combined RGB-to-YIQ operation using the original
            # arguments: 1, 0, 1.
            RGB_TO_YIQ_inplace(source, 1, 0, 1)

            # Display the processed image.
            SCREEN.fill((10, 10, 50))
            SCREEN.blit(source, (0, 0))

            # Update FPS statistics and present the frame.
            CLOCK.tick(2000)
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()

            FRAME += 1

            # Update the window title with performance information.
            pygame.display.set_caption(
                "Test RGB_TO_YIQ_I0_inplace %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Restore the original image because the operation is in place.
            source = source_cp.copy()


class Testbufferize(unittest.TestCase):
    """Test image-buffer utilities and the radial-gradient generator."""

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Run the gradient display loop and retain buffer experiments."""

        # Prepare a smaller source image for the buffer experiments below.
        w = 400
        h = 600
        source = pygame.image.load('../Assets/px.png').convert(24)
        source = pygame.transform.smoothscale(source, (w, h))

        # Keep a copy of the source for possible buffer-processing tests.
        source_cp = source.copy()

        pygame.display.set_caption("demo bufferize")

        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        # Allow NumPy to display large arrays in full during debugging.
        # This setting can produce very large console output.
        numpy.set_printoptions(threshold=sys.maxsize)

        while GAME:
            # Handle input and exit when Escape is pressed.
            pygame.event.pump()
            for event in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # The following commented examples are alternative ways to
            # convert, reshape, map, or reconstruct image pixel buffers.

            # Remove alpha data from a buffer and reshape it as RGB:
            # rgb_array = RemoveAlpha(
            #     numpy.frombuffer(
            #         source.get_buffer(),
            #         dtype=numpy.uint8
            #     ).reshape(w, h, 4)
            # )

            # Convert an RGB array to a packed buffer and back:
            # buffer = bufferize(rgb_array)
            # rgb_array = unbufferize(buffer, w, h, 3)
            # surface = make_surface(numpy.array(rgb_array))

            # Resize a surfarray:
            # arr = resize_array(pixels3d(source), 400, 300)
            # surface = make_surface(numpy.array(arr))

            # Construct an RGBA buffer from RGB and alpha arrays:
            # rgba_array = make_rgba_array(
            #     pixels3d(source),
            #     pygame.surfarray.pixels_alpha(source),
            #     True
            # )
            # surface = pygame.image.frombuffer(
            #     rgba_array, (w, h), 'RGBA'
            # ).convert_alpha()

            # Construct a surface from separate colour channels:
            # surface = channels_to_surface(
            #     pygame.surfarray.array_red(source),
            #     pygame.surfarray.array_green(source),
            #     pygame.surfarray.array_blue(source),
            #     pygame.surfarray.array_alpha(source),
            #     tmp_array_=None
            # ).convert_alpha()

            # Convert between a mapped 2D pixel array and an RGB array:
            # array2d = pygame.surfarray.map_array(source, pixels3d(source))
            # preallocated_array = numpy.empty((w, h, 3), dtype=numpy.uint8)
            # rgb_array = unmapping_array(array2d, preallocated_array)
            # surface = pygame.Surface((w, h))
            # pygame.pixelcopy.array_to_surface(surface, rgb_array)

            # Create a radial gradient.
            # Note that the requested size is 800x800, independent of w and h.
            surface = radial_gradient(
                800,
                800,
                offset_x=0.5,
                offset_y=0.5,
                color_start=(255, 0, 0),
                color_end=(12, 64, 220)
            ).convert()

            # Clear the display and draw the gradient at the top-left corner.
            # If SCREEN is smaller than 800x800, the image will be clipped.
            SCREEN.fill((10, 10, 50))
            SCREEN.blit(surface, (0, 0))

            # Measure frame rate and present the frame.
            CLOCK.tick(2000)
            t = CLOCK.get_fps()
            # avg.append(t)
            # avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()

            # Display the current FPS and dimensions in the window title.
            pygame.display.set_caption(
                "Test bufferize %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )


class Testblur1d(unittest.TestCase):
    """Test the blur3d_cp operation through a display loop."""

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Blur an RGB pixel array and display the resulting image."""

        # Load an RGBA image and resize it.
        source = pygame.image.load('../Assets/px.png').convert_alpha()
        source = pygame.transform.smoothscale(source, (800, 600))

        # Save the original image because the processing result is temporary.
        source_cp = source.copy()

        pygame.display.set_caption("demo blur1d")

        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        while GAME:
            # Handle input and exit on Escape.
            pygame.event.pump()
            for event in pygame.event.get():
                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Alternative blur implementations:
            # blur1d(
            #     source.get_buffer(),
            #     800, 600,
            #     npass=1,
            #     format_32=True
            # )
            #
            # blur(source)

            # Obtain the RGB pixel view, blur it, and interpret the result
            # as a packed RGB buffer for an 800x600 surface.
            source = pygame.image.frombuffer(
                blur3d_cp(pixels3d(source)),
                (800, 600),
                'RGB'
            )

            # Draw the blurred image.
            SCREEN.fill((10, 10, 50))
            SCREEN.blit(source, (0, 0))

            # Measure performance and update the FPS overlay.
            CLOCK.tick(2000)
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()

            FRAME += 1

            # Update the title bar.
            pygame.display.set_caption(
                "Test blur1d %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )

            # Restore the original image for the next frame.
            source = source_cp.copy()


class Testbrightness_gpu(unittest.TestCase):
    """Test the GPU-accelerated brightness effect."""

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Apply the GPU brightness operation and display the result."""

        # Skip the test if CuPy or the GPU functionality is unavailable.
        if not _CUPY:
            return

        # Calculate the CUDA grid and block dimensions for an 800x600 image.
        grid, block = grid_block(800, 600)

        # Load the background image and remove its per-surface alpha setting.
        background = pygame.image.load('../Assets/Aliens.jpg').convert()
        background.set_alpha(None)

        # Preserve the original image so brightness is not compounded.
        background_cp = background.copy()

        pygame.display.set_caption("demo brightness_gpu")

        MOUSE_POS = [0, 0]
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        while GAME:
            # Process input events, including mouse movement and Escape.
            pygame.event.pump()

            for event in pygame.event.get():
                if event.type == pygame.MOUSEMOTION:
                    MOUSE_POS = event.pos

                keys = pygame.key.get_pressed()

                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the GPU brightness effect using the precomputed
            # CUDA grid and block configuration.
            background = brightness_gpu(background, 0.1, grid, block)

            # Draw the processed background.
            SCREEN.fill((0, 0, 0))
            SCREEN.blit(background, (0, 0))

            # Update the FPS overlay and display the frame.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()

            # Update the clock after presenting the frame.
            CLOCK.tick()
            FRAME += 1

            # Restore the original image before the next GPU operation.
            background = background_cp.copy()

            # Update the window title with the current FPS.
            pygame.display.set_caption(
                "Demo brightness_gpu %s fps"
                "(%sx%s)" % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
            )


class Testemboss3x3_gpu(unittest.TestCase):
    """Test the GPU-accelerated 3x3 emboss effect."""

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Apply the emboss effect to an image and display the result."""

        # Skip the test if CuPy or GPU support is unavailable.
        if not _CUPY:
            return

        # Load the background image and convert it to a display-compatible
        # surface without per-surface alpha blending.
        background = pygame.image.load(
            '../Assets/Aliens.jpg'
        ).convert()
        background.set_alpha(None)

        # Preserve the original image so that the emboss effect is applied
        # independently to each frame rather than cumulatively.
        background_cp = background.copy()

        pygame.display.set_caption("demo emboss3x3_gpu")

        # Store the latest mouse position if mouse-motion handling is needed.
        MOUSE_POS = [0, 0]

        # Initialize the frame counter, clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        while GAME:
            # Pump the event system and process pending events.
            pygame.event.pump()

            for event in pygame.event.get():
                # Record the current mouse position.
                if event.type == pygame.MOUSEMOTION:
                    MOUSE_POS = event.pos

                # Exit the demo when Escape is pressed.
                keys = pygame.key.get_pressed()
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the GPU-accelerated 3x3 emboss filter.
            # The function's returned surface becomes the image to display.
            background = emboss3x3_gpu(background)

            # Clear the screen and draw the embossed image.
            SCREEN.fill((0, 0, 0))
            SCREEN.blit(background, (0, 0))

            # Retrieve the measured FPS, record it, and draw the FPS overlay.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the completed frame.
            pygame.display.flip()

            # Update the clock and frame counter.
            CLOCK.tick()
            FRAME += 1

            # Restore the original pixels before processing the next frame.
            background = background_cp.copy()

            # Update the window title with the current FPS and dimensions.
            pygame.display.set_caption(
                "Demo emboss3x3_gpu %s fps"
                "(%sx%s)" % (
                    round(CLOCK.get_fps(), 2),
                    WIDTH,
                    HEIGHT
                )
            )


class Testbilateral_gpu(unittest.TestCase):
    """Test the GPU-accelerated bilateral filter."""

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Apply bilateral filtering to an image and display the result."""

        # Skip the test if CuPy/GPU support is unavailable.
        if not _CUPY:
            return

        # Load the background image as a display-compatible RGB surface.
        background = pygame.image.load(
            '../Assets/Aliens.jpg'
        ).convert()
        background.set_alpha(None)

        # Preserve the original image so the effect does not accumulate.
        background_cp = background.copy()

        pygame.display.set_caption("demo bilateral_gpu")

        # Track the mouse position if needed by additional interaction.
        MOUSE_POS = [0, 0]

        # Initialize the frame counter, clock, loop flag, and FPS history.
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        while GAME:
            # Process pending events.
            pygame.event.pump()

            for event in pygame.event.get():
                # Store the latest mouse coordinates.
                if event.type == pygame.MOUSEMOTION:
                    MOUSE_POS = event.pos

                # Exit when Escape is pressed.
                keys = pygame.key.get_pressed()
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the bilateral filter with the original parameter value.
            background = bilateral_gpu(background, 5)

            # Clear the display and draw the filtered image.
            SCREEN.fill((0, 0, 0))
            SCREEN.blit(background, (0, 0))

            # Measure the FPS and draw the FPS overlay.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)

            # Present the rendered frame.
            pygame.display.flip()

            # Update the frame timer and frame counter.
            CLOCK.tick()
            FRAME += 1

            # Restore the source before applying the filter again.
            background = background_cp.copy()

            # Display the current FPS and window dimensions in the title bar.
            pygame.display.set_caption(
                "Demo bilateral_gpu %s fps"
                "(%sx%s)" % (
                    round(CLOCK.get_fps(), 2),
                    WIDTH,
                    HEIGHT
                )
            )


class Testsaturation_gpu(unittest.TestCase):
    """Test the GPU-accelerated saturation adjustment."""

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Adjust image saturation and display the processed image."""

        # Skip the test if CuPy/GPU support is unavailable.
        if not _CUPY:
            return

        # Calculate the CUDA launch configuration for an 800x600 image.
        grid, block = grid_block(800, 600)

        # Load the image, convert it to RGB, and resize it to 800x600.
        background = pygame.image.load(
            '../Assets/Aliens.jpg'
        ).convert()
        background = pygame.transform.smoothscale(
            background, (800, 600)
        )
        background.set_alpha(None)

        # Keep a clean copy for each iteration.
        background_cp = background.copy()

        pygame.display.set_caption("demo saturation_gpu")

        # Track the mouse position and number of rendered frames.
        MOUSE_POS = [0, 0]
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        while GAME:
            # Handle events and keyboard input.
            pygame.event.pump()

            for event in pygame.event.get():
                if event.type == pygame.MOUSEMOTION:
                    MOUSE_POS = event.pos

                # Stop the loop when Escape is pressed.
                keys = pygame.key.get_pressed()
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the saturation operation using the precomputed grid,
            # block dimensions, and the original saturation parameter.
            background = saturation_gpu(
                background, grid, block, 0.5
            )

            # Draw the processed image on the display.
            SCREEN.fill((0, 0, 0))
            SCREEN.blit(background, (0, 0))

            # Update FPS statistics and render the FPS overlay.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()

            # Update the clock and rendered-frame counter.
            CLOCK.tick()
            FRAME += 1

            # Restore the original pixels before the next iteration.
            background = background_cp.copy()

            # Update the window title with performance information.
            pygame.display.set_caption(
                "Demo saturation_gpu %s fps"
                "(%sx%s)" % (
                    round(CLOCK.get_fps(), 2),
                    WIDTH,
                    HEIGHT
                )
            )


class Testmirroring_gpu(unittest.TestCase):
    """Test the GPU-accelerated image mirroring operation."""

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Apply GPU mirroring to an image and display the result."""

        # Skip the test if CuPy/GPU support is unavailable.
        if not _CUPY:
            return

        # Calculate the CUDA launch configuration for an 800x600 image.
        grid, block = grid_block(800, 600)

        # Load the image as a 24-bit RGB surface and resize it.
        background = pygame.image.load(
            '../Assets/Aliens.jpg'
        ).convert(24)
        background = pygame.transform.smoothscale(
            background, (800, 600)
        )

        # Preserve the original image so the operation is repeated
        # on the same input instead of on the previous result.
        background_cp = background.copy()

        pygame.display.set_caption("demo mirroring_gpu")

        # Store the latest mouse position and frame count.
        MOUSE_POS = [0, 0]
        FRAME = 0
        CLOCK = pygame.time.Clock()
        GAME = True
        avg = []

        while GAME:
            # Process pending events.
            pygame.event.pump()

            for event in pygame.event.get():
                if event.type == pygame.MOUSEMOTION:
                    MOUSE_POS = event.pos

                # Exit when the user presses Escape.
                keys = pygame.key.get_pressed()
                if keys[pygame.K_ESCAPE]:
                    GAME = False
                    break

            # Apply the GPU mirroring operation.
            # The False argument is retained from the original test.
            background = mirroring_gpu(
                background, grid, block, False
            )

            # Clear the screen and draw the mirrored image.
            SCREEN.fill((0, 0, 0))
            SCREEN.blit(background, (0, 0))

            # Update FPS statistics and display the overlay.
            t = CLOCK.get_fps()
            avg.append(t)
            avg = show_fps(SCREEN, t, avg)
            pygame.display.flip()

            # Limit the frame rate to 2000 FPS and update the frame count.
            CLOCK.tick(2000)
            FRAME += 1

            # Restore the original image for the next iteration.
            background = background_cp.copy()

            # Display the current FPS and dimensions in the title bar.
            pygame.display.set_caption(
                "Demo mirroring_gpu %s fps"
                "(%sx%s)" % (
                    round(CLOCK.get_fps(), 2),
                    WIDTH,
                    HEIGHT
                )
            )


class Testbubble_sort(unittest.TestCase):
    """Test the bubble_sort utility function."""

    # pylint: disable=too-many-statements
    @staticmethod
    def runTest() -> None:
        """Prepare the bubble-sort test and timing utilities."""

        # Import the utility being tested.
        from PygameShader.misc import bubble_sort

        # Import timeit for measuring execution time.
        import timeit

        # Add the test data, bubble_sort call, and timing assertions here.


def run_testsuite():

    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    test_classes = [
        ShaderRgbToBgrInplace,
        TestShaderRgbToBrgInplace,
        TestShaderGreyscaleLuminosity24Inplace,
        TestShaderSepia24Inplace,

        TestShaderColorReduction24Inplace,
        TestShaderInvertSurface24bitInplace,

        TestShaderBlur5x5Array24Inplace,
        TestShaderWave24bitInplace,

        TestShaderPlasmaInplace,
        TestShaderPlasma24bitInplace,
        TestShaderBrightness24Inplace,
        TestShaderBrightness3d,
        TestShaderSaturationArray24Inplace,
        TestShaderBpf24Inplace,
        TestShaderBloomEffectArray24,
        TestShaderFisheye24Inplace,
        TestShaderTvScanlineInplace,
        TESTHeatmapSurface24ConvInplace,
        TestPredatorVisionMode,
        TestShaderBloodInplace,
        TestShaderSharpenFilterInplace,
        TestshaderFireEffect,
        TestshaderFireEffect1,
        TestLateralDampeningEffect,
        TestDampeningEffect,
        TestMirroringInplace,
        TestShaderCloudEffect,
        TestTunnelRender24,
        TestTunnelRender32,
        TestShaderRipple,
        TestRgbSplit,
        TestShaderHorizontalGlitch24Inplace,
        TestShaderHeatwave24VerticalInplace,
        TestShaderCartoon,
        TestShaderBlend24,
        TestDirtLens,
        Testhsv_effect,
        Testhsv3d,
        Testhsv1d,
        Testhsv1d_cp,

        Testhsl3d,
        Testhsl1d,

        TestShaderMedianGrayscaleFilter24Inplace,

        Testinvert3d,
        Testinvert1d,
        Testinvert1d_cp,
        Testbrightness_bpf,
        Testbpf,

        Testdithering,
        Testdithering_inplace,
        Testdithering_atkinson,
        Testconvert_27,
        Testbilateral,
        Testemboss,
        Testemboss_gray,
        Testemboss_inplace,
        Testemboss1d,
        Testbilinear,
        Testsepia_1d,
        Testsepia_3d,
        Testmedian,
        Testpainting,
        Testpixels,
        Testsobel,
        Testsobel_1d,
        Testsobel_fast,
        Testsharpen_1d,
        Testsharpen_1d_cp,
        Testmirroring_array,
        Testwave32,

        Testwavelength2rgb,
        Testsaturation1d,
        TestShaderSaturation3d,
        Testsaturation1d_cp,
        Testsharpen32,
        Testdithering_atkinson1d,
        Testpixelation,
        Testblend1d,

        Testarea24_c,
        Testshader_bloom_fast1,
        Testswirl32,
        Testbrightness1d_copy,
        Testwave_static,
        # Testsaturation_mask
        # Testsaturation_mask_inplace
        Testalpha_blending,
        Testalpha_blending_inplace,

        # cdef
        # Testfiltering_inplace_c
        # Testfiltering1d_inplace_c

        Testzoom_inplace,
        Testzoom,
        Testbloom_effect_array24_c2,
        # Testbpf24_c2
        # Testfiltering24_c
        # Testblur3d_cp_c
        Testblur1d_cp,
        Testchromatic,
        Testdithering1D_atkinson_c,
        TestRGB_TO_YIQ_I0_inplace,
        Testbufferize,
        Testblur1d
    ]

    for test_class in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(test_class))

    global _CUPY
    gpu_test_classes = []
    if _CUPY:
        gpu_test_classes =\
        [
            TestLight_GPU,
            TestShaderRippleGpu,
            Testbrightness_gpu,
            Testemboss3x3_gpu,
            Testbilateral_gpu,
            Testsaturation_gpu,
            Testmirroring_gpu
        ]
    for test_class in gpu_test_classes:
        suite.addTests(loader.loadTestsFromTestCase(test_class))

    unittest.TextTestRunner(verbosity=2).run(suite)

    sys.exit(0)


if __name__ == '__main__':
    run_testsuite()
    sys.exit(0)
