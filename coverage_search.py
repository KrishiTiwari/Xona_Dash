"""Find DOP locations on a sampled geographic grid."""
import numpy as np

from ground import observer_frame, visibility_dop

COARSE_DEGREES = 4
REFINED_DEGREES = 0.5


def search_coverage(positions, minimum_elevation, altitude_km):
    """Return one best coordinate per sampled window and the highest visibility sample."""
    latitude, longitude = np.meshgrid(np.arange(-90, 91, COARSE_DEGREES),
                                      np.arange(-180, 180, COARSE_DEGREES), indexing="ij")
    coordinates = np.column_stack((latitude.ravel(), longitude.ravel()))
    sites, axes = observer_frame(coordinates[:, 0], coordinates[:, 1], altitude_km)
    up = axes[:, 2]
    site_norm = np.sum(sites**2, axis=1)
    site_up = np.sum(sites * up, axis=1)
    threshold = np.sin(np.radians(minimum_elevation)) - 1e-12
    shifts = np.arange(-2, 2.1, REFINED_DEGREES)
    offsets = np.array(np.meshgrid(shifts, shifts, indexing="ij")).reshape(2, -1).T
    windows = []
    maximum = None
    previous_match = -2
    rank = min(4, positions.shape[1])

    for index, spacecraft in enumerate(positions):
        sat_norm = np.sum(spacecraft**2, axis=1)
        distance = np.sqrt(sat_norm[:, None] + site_norm - 2 * (spacecraft @ sites.T))
        elevation_sine = (spacecraft @ up.T - site_up) / distance
        counts = np.count_nonzero(elevation_sine >= threshold, axis=0)
        score = np.partition(elevation_sine, -rank, axis=0)[-rank]
        best_count = int(counts.max())
        best_locations = np.flatnonzero(counts == best_count)
        best_coarse = best_locations[score[best_locations].argmax()]
        if maximum is None or best_count > maximum[3]:
            maximum = (index, *coordinates[best_coarse], best_count)
        if rank < 4:
            continue

        seeds = np.union1d(np.argpartition(score, -4)[-4:], [best_coarse])
        refined = (coordinates[seeds, None, :] + offsets).reshape(-1, 2)
        refined[:, 0] = np.clip(refined[:, 0], -90, 90)
        refined[:, 1] = (refined[:, 1] + 180) % 360 - 180
        local_sites, local_axes = observer_frame(refined[:, 0], refined[:, 1], altitude_km)
        delta = spacecraft - local_sites[:, None, :]
        direction = np.einsum("lsi,lki->lsk", delta, local_axes) / np.linalg.norm(delta, axis=2)[..., None]
        local_count, dop = visibility_dop(direction, minimum_elevation)
        if local_count.max() > maximum[3]:
            max_index = int(local_count.argmax())
            maximum = (index, *refined[max_index], int(local_count[max_index]))
        pdop = dop[:, 0]
        if not np.isfinite(pdop).any():
            continue
        best = int(np.nanargmin(pdop))
        match = (index, *refined[best], int(local_count[best]), float(pdop[best]))
        if index != previous_match + 1:
            windows.append(match)
        elif match[-1] < windows[-1][-1]:
            windows[-1] = match
        previous_match = index

    return sorted(windows, key=lambda match: match[-1]), maximum
