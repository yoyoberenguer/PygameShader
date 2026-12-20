import pygame
import random
import sys
pygame.init()
pygame.mixer.init()
from shader import shader_bloom_fast1, bloom
from gaussianBlur5x5 import blur

width = 800
height = 600
screen = pygame.display.set_mode((width, height))


def roots():
    segments=[]
    x=400
    y=0
    while y < 600:
        prochain_y=y+random.randint(5,15)
        prochain_x = x + random.randint(-15, 15)
        segments.append(((x, y), (prochain_x, prochain_y)))
        if random.randint(1,100)<=5:
            nouvelle_branche=branches(prochain_x, prochain_y)
            segments.extend(nouvelle_branche)
        x=prochain_x
        y=prochain_y
    return segments

def branches(x_depart,y_depart):
    segments_branches=[]
    x=x_depart
    y=y_depart
    y_maximum=y_depart+random.randint(40,300)
    poussee=random.choice([-8, 8])
    while y < y_maximum:
        prochain_y=y+random.randint(5, 15)
        prochain_x=x + random.randint(-10, 10)+poussee
        segments_branches.append(((x, y), (prochain_x, prochain_y)))
        x=prochain_x
        y=prochain_y
    return segments_branches

temps_debut_flash = 0
duree_du_flash = 0
mon_eclair=roots()
doit_afficher=True

running=True
clock = pygame.time.Clock()
while running:



    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running=False

        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                pass
    mon_eclair=roots()
    #doit_afficher=True
    temps_debut_flash = pygame.time.get_ticks()
    duree_du_flash = 500



    temps_actuel = pygame.time.get_ticks()

    if doit_afficher and (temps_actuel - temps_debut_flash < duree_du_flash):

        screen.fill((0, 0, 0))

        pass


    else:
        screen.fill((0,0,0))
        #doit_afficher=False
        pass

    if doit_afficher:
        for segment in mon_eclair:
            pygame.draw.aaline(screen,(180, 210, 255),segment[0], segment[1], 1) # random.randint(1, 5))

    bloom(screen, threshold_=0)

    shader_bloom_fast1(screen, saturation_=True)

    pygame.display.flip()

    clock.tick(30)



pygame.quit()
sys.exit()