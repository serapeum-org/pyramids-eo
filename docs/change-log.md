## 0.12.6 (2026-12-25)

### BREAKING CHANGE

- import paths move - pyramids_eo.registry becomes
pyramids_eo.sensors.registry and pyramids_eo.readers becomes
pyramids_eo.sensors.readers; no compatibility shims.

### Feat

- **drivers**: pre-empt GDAL for a zipped Sentinel-2 product (#145)
- **readers**: add a native Himawari AHI (HSD) reader (#144)
- **readers**: add native Sentinel-3 OLCI and SLSTR readers (#137)
- **earthengine**: recover an unparseable EEDAI CRS so MODIS-class assets read (#124)
- **drivers**: register the EO readers as pyramids.raster_drivers plugins (#123)
- **spectral**: add sensor-specific tasseled-cap transform (#118)
- **composites**: add viewing geometry and a local Rayleigh correction (#94)
- **composites**: add sunz_correct and sunz_reduce helpers (#89)
- **earthengine**: complete the Earth Engine reader on pyramids-gis 0.56 (#71)
- **sentinel**: add Sentinel-2 reader on GDAL's SENTINEL2 driver (#70)
- **composites**: add the composite output pipeline (#53)
- **readers**: read several FCI channels in one call (#54)
- **readers**: add real FCI L1C and SEVIRI native byte decoders (#46)
- **earthengine**: add oversize tiling and local mosaic to from_earthengine (#41)

### Fix

- **release**: write the changelog on bump so Release bodies carry notes (#172)
- **readers**: correct AHI segment stitching against real granules (#146)
- **deps**: raise the pyramids-core floor to 0.73.0 so the EE collection reduces (#138)
- **earthengine**: densify the back-transform so a projected window is fully covered (#126)
- **deps**: raise the pyramids-gis floor to 0.69.0 (#120)
- **deps**: upgrade pyramids-gis to 0.64.0 and adapt to its breaking changes (#112)
- **readers**: un-mirror the FCI L1C geotransform x axis (#88)
- **sentinel**: keep the full bbox window so the grid is stable (#87)

### Refactor

- **stac**: dispatch build_signer through a signer-name registry (#140)
- **sensors**: move registry and readers under pyramids_eo.sensors (#44)

## 0.1.0 (2026-08-17)

### Feat

- **earthengine**: add turnkey Google Earth Engine reader (#27)
- **eo**: add day/night compositing, FCI/SEVIRI readers and calibration (#26)
- **stac**: add EO provider STAC signers (PC/Earthdata/CDSE/BDC) (#14)
