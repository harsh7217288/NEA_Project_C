"""Illustrative synthetic encounter, using the exported decision threshold."""
from .asteroid import predict

example = dict(est_diameter_min=0.13321, est_diameter_max=0.29787,
               relative_velocity=51234.56, miss_distance=18543210, absolute_magnitude=21.5)

if __name__ == '__main__':
    print(predict(example))
