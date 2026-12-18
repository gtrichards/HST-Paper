"""
rebinning/small_pix_filter.py
Migrated from: Trevor Code/Small_Pix_Filter_TVM.py
Migration date: 2026-04-30
No algorithmic changes — only header added.

Original filename: 11_Pix_Filter.py
"""

import math
import numpy as np
import scipy
from scipy import stats
import matplotlib
import matplotlib.pyplot as plt


#100 is necessary to fit the G130M images better...
def pixel_filter(wavelength, flux, fluxerr, Identifier, Instrument, Cont_Type, PLOT=False):
    """Instrument-dependent running median (used by the reduction, rebinning/).

    Not called when the adopted fits are made (traced 2026-12-18 on three
    objects); not part of the measurement.  The fit uses SDSS_pixel_filter
    below.
    """
    if Instrument == "COS":
       filterval = 5
       filterval2 = 6
    elif Instrument == "HSLA":
       filterval = 20
       filterval2 = 21
    elif Instrument == "STIS":
       filterval = 5
       filterval2 = 6
    elif Instrument == "FOS":
       filterval = 30
       filterval2 = 31
    elif Instrument == "GHRS":
       filterval = 5
       filterval2 = 6
    elif Instrument == "SDSS-RM":
       filterval = 60
       filterval2 = 61
    elif Instrument == "IUE":
       # Added 2026-11-03.  IUE low dispersion (MXLO) samples at about 1.5 A per
       # pixel with a resolution element near 6 A, so 11 pixels is about 2.7
       # resolution elements -- wide enough to define a local median, narrow
       # enough that the window does not span the C IV line, which is 30-40 A
       # across in these objects.  The existing values are empirical rather than
       # derived (COS and STIS 5, FOS 30, HSLA 20, SDSS-RM 60), so this is a
       # judgement in the same spirit; GTR should change it if the spike
       # rejection looks wrong on the figures.
       filterval = 11
       filterval2 = 12

    indices = ~np.isnan(flux) #indices we'll look at

   # AP: Updated defensive check - mirror construction needs at least 2 valid pixels.
   # If n_valid <= 1, return NaNs so pathological exposures are skipped gracefully.
   # Otherwise shrink filter width when valid coverage is shorter than default window.
    n_valid = indices.sum()
    if n_valid <= 1:
       return np.full_like(flux, np.nan)
    if n_valid < filterval + 1:
       filterval = n_valid - 1
       filterval2 = filterval + 1

    if Cont_Type == "S/N":
       #Horizontally flip the fluxes:
       end        = np.flipud(flux[indices][-filterval2-1:])/np.flipud(fluxerr[indices][-filterval2-1:])
       end_wave   = wavelength[indices][-filterval2-1:]
       start      = (flux[indices][:filterval+1])/(fluxerr[indices][:filterval+1])
       start_wave = wavelength[indices][:filterval+1]

    elif Cont_Type == "Fluxerrs":
       end        = fluxerr[indices][-filterval2-1:]
       end_wave   = wavelength[indices][-filterval2-1:]
       start      = fluxerr[indices][:filterval+1]
       start_wave = wavelength[indices][:filterval+1]

    elif Cont_Type == "Fluxes":
       end        = flux[indices][-filterval2-1:]
       end_wave   = wavelength[indices][-filterval2-1:]
       start      = flux[indices][:filterval+1]
       start_wave = wavelength[indices][:filterval+1]

    right_median = np.nanmedian(end)
    left_median  = np.nanmedian(start)

    new_left_wave   = np.zeros(filterval)
    new_right_wave  = np.zeros(filterval)
    new_left_flux   = np.zeros(filterval)
    new_right_flux  = np.zeros(filterval)
    wave_devs_left  = np.zeros(filterval)
    wave_devs_right = np.zeros(filterval)
    flux_devs_left  = np.zeros(filterval)
    flux_devs_right = np.zeros(filterval)

    #Now flipping the mirrored spectra over the left and right medians:
    for k in range(filterval):
        wave_devs_left[-k-1]  = start_wave[k+1] - min(start_wave) #mirror across 0th pixel
        new_left_wave[-k-1]   = -2*wave_devs_left[-k-1] + start_wave[k+1]
        flux_devs_left[-k-1]  = start[k+1] - start[0] #left_median - TVM changed to edge pixel since I think that's right?
        new_left_flux[-k-1]   = -2*flux_devs_left[-k-1]+start[k+1] #want to add to mirrored array starting at end and moving left

        wave_devs_right[k]    = end_wave[-k-2] - max(end_wave)
        new_right_wave[k]     = -2*wave_devs_right[k] + end_wave[-k-2]
        flux_devs_right[k]    = end[-k-2] - end[-1] #right_median
        new_right_flux[k]     = -2*flux_devs_right[k]+end[-k-2]

    if Cont_Type == "S/N":
       extended_flux_array = np.concatenate((new_left_flux, flux/fluxerr, new_right_flux), axis=0)
    elif Cont_Type == "Fluxerrs":
       extended_flux_array = np.concatenate((new_left_flux, fluxerr, new_right_flux), axis=0)
    elif Cont_Type == "Fluxes":
       extended_flux_array = np.concatenate((new_left_flux, flux, new_right_flux), axis=0)

    continuum = [np.nanmedian(extended_flux_array[l-filterval:l+filterval]) if 1 else 0 for l in np.arange(filterval, len(flux)+filterval, 1)]
    continuum = np.asarray(continuum)

    return continuum


def SDSS_pixel_filter(wavelength, data, npix=20):
    """Running median of `data` over a window of about `npix` pixels.

    Used in the fit by ica/spec_morph.morph2 with npix = 300 (or one less than
    the spectrum length, if shorter), on both the spectrum's continuum and the
    reference continuum: the "smoothed over 300 pixels" of Section 2.6.

    Parameters
    ----------
    wavelength : array (N,)
        Wavelengths of the pixels.  Only used to build mirrored wavelengths
        that are never used in the result (new_left_wave, new_right_wave).
    data : array (N,)
        Values to filter; NaNs are ignored by the median.
    npix : int
        Window length in pixels.

    Returns
    -------
    continuum : array (N,)
        For pixel i, the nanmedian of the padded array over original indices
        i - npix//2 ... i + npix//2 - 1, i.e. npix pixels for even npix
        (the window has one more pixel on the blue side than on the red).

    Edge handling: npix//2 pixels are added beyond each end by point
    reflection through the end value: a pixel k places in from the end,
    with value v, is mirrored to 2*v_end - v.  This keeps a sloped continuum
    sloped at the edges instead of flattening it, as a plain median would.
    The mirror is built from the non-NaN values only (data[indices]), but the
    padding is attached to the full array, NaNs included.
    """
    # npix//2 pixels each side; filterval2 = filterval + 1 makes `end` one
    # element longer than `start` (both include the edge pixel itself).
    filterval  = npix//2
    filterval2 = npix//2+1

    indices = ~np.isnan(data) #indices we'll look at

    end        = data[indices][-filterval2-1:]
    end_wave   = wavelength[indices][-filterval2-1:]
    start      = data[indices][:filterval+1]
    start_wave = wavelength[indices][:filterval+1]

    # right_median and left_median are computed but not used (the reflection
    # below is through the edge pixel, not the median; see Trevor's note).
    right_median = np.nanmedian(end)
    left_median  = np.nanmedian(start)

    new_left_wave   = np.zeros(filterval)
    new_right_wave  = np.zeros(filterval)
    new_left_flux   = np.zeros(filterval)
    new_right_flux  = np.zeros(filterval)
    wave_devs_left  = np.zeros(filterval)
    wave_devs_right = np.zeros(filterval)
    flux_devs_left  = np.zeros(filterval)
    flux_devs_right = np.zeros(filterval)

    # Build the padding.  For k = 0..filterval-1, the pixel k+1 places in from
    # the blue edge (value start[k+1]) is reflected through the edge value
    # start[0]: new = start[0] - (start[k+1] - start[0]) = 2*start[0] - start[k+1],
    # stored k+1 places to the LEFT of the edge (index -k-1 of the padding).
    # The red edge is the same with end[-1] and end[-k-2].
    #Now flipping the mirrored spectra over the left and right medians:
    for k in range(filterval):
        wave_devs_left[-k-1]  = start_wave[k+1] - min(start_wave) #mirror across 0th pixel
        new_left_wave[-k-1]   = -2*wave_devs_left[-k-1] + start_wave[k+1]
        flux_devs_left[-k-1]  = start[k+1] - start[0] #left_median - TVM changed to edge pixel since I think that's right?
        new_left_flux[-k-1]   = -2*flux_devs_left[-k-1]+start[k+1] #want to add to mirrored array starting at end and moving left

        wave_devs_right[k]    = end_wave[-k-2] - max(end_wave)
        new_right_wave[k]     = -2*wave_devs_right[k] + end_wave[-k-2]
        flux_devs_right[k]    = end[-k-2] - end[-1] #right_median
        new_right_flux[k]     = -2*flux_devs_right[k]+end[-k-2]

    # Original pixel i sits at index l = i + filterval of the padded array; the
    # slice [l-filterval : l+filterval] is original pixels i-filterval ...
    # i+filterval-1 (2*filterval values, end exclusive).
    extended_data_array = np.concatenate((new_left_flux, data, new_right_flux), axis=0)
    continuum = np.array([np.nanmedian(extended_data_array[l-filterval:l+filterval]) for l in np.arange(filterval, len(data)+filterval, 1)])

    return continuum
