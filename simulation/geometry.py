"""Separating-axis test for road vehicles, in metres."""
import numpy as np

LENGTH = 4.8
WIDTH = 1.9
L, W = LENGTH, WIDTH


def rectangle_overlap(x,y,heading,ox,oy):
    # Separating axis theorem, one oriented ego and one road-aligned other.
    c=np.cos(heading);s=np.sin(heading);dx=ox-x;dy=oy-y
    return ((np.abs(dx)<L/2+L/2*np.abs(c)+W/2*np.abs(s)) &
            (np.abs(dy)<W/2+L/2*np.abs(s)+W/2*np.abs(c)) &
            (np.abs(dx*c+dy*s)<L/2+L/2*np.abs(c)+W/2*np.abs(s)) &
            (np.abs(-dx*s+dy*c)<W/2+L/2*np.abs(s)+W/2*np.abs(c)))
