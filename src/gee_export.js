
// ============================================
// GOOGLE EARTH ENGINE - GHANA FIRE DATA EXPORT
// Run this at: https://code.earthengine.google.com/
// ============================================

// Define study area
var ghana = ee.Geometry.Rectangle(-3.5, 8.0, 1.5, 11.5);
Map.centerObject(ghana, 6);
Map.addLayer(ghana, {}, 'Study Area');

// Time period
var startYear = 2001;
var endYear = 2024;

print('Study area:', ghana);
print('Period:', startYear, '-', endYear);

// ============================================
// 1. FIRE DATA (TARGET VARIABLE)
// ============================================

// MODIS Burned Area (Monthly)
var mcd64 = ee.ImageCollection('MODIS/006/MCD64A1')
  .filterBounds(ghana)
  .filterDate('2001-01-01', '2024-12-31')
  .select('BurnDate');

// MODIS Active Fires (Daily)
var mcd14 = ee.ImageCollection('MODIS/006/MCD14ML')
  .filterBounds(ghana)
  .filterDate('2001-01-01', '2024-12-31')
  .select('FireMask');

print('Fire data loaded');

// ============================================
// 2. CLIMATE PREDICTORS
// ============================================

// CHIRPS Precipitation
var chirps = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
  .filterBounds(ghana)
  .filterDate('2001-01-01', '2024-12-31')
  .select('precipitation');

// FLDAS Soil Moisture
var fldas = ee.ImageCollection('NASA/FLDAS/NOAH01/C/GL/M/V001')
  .filterBounds(ghana)
  .filterDate('2001-01-01', '2024-12-31')
  .select('SoilMoi00_10cm_tavg');

// TerraClimate (includes VPD, PDSI)
var terraclimate = ee.ImageCollection('IDAHO_EPSCOR/TERRACLIMATE')
  .filterBounds(ghana)
  .filterDate('2001-01-01', '2024-12-31')
  .select(['tmmx', 'tmmn', 'vpd', 'pdsi', 'soil']);

print('Climate data loaded');

// ============================================
// 3. VEGETATION PREDICTORS
// ============================================

// MODIS NDVI
var modis_ndvi = ee.ImageCollection('MODIS/061/MOD13A2')
  .filterBounds(ghana)
  .filterDate('2001-01-01', '2024-12-31')
  .select('NDVI');

// MODIS LAI
var modis_lai = ee.ImageCollection('MODIS/061/MCD15A3H')
  .filterBounds(ghana)
  .filterDate('2001-01-01', '2024-12-31')
  .select('Lai');

print('Vegetation data loaded');

// ============================================
// 4. TOPOGRAPHY (STATIC)
// ============================================

var srtm = ee.Image('USGS/SRTMGL1_003').select('elevation');
var slope = ee.Terrain.slope(srtm);

// ============================================
// CREATE SAMPLING POINTS
// ============================================

// Create a grid of points (every 0.1 degree = same as ERA5)
var lat = ee.List.sequence(8.0, 11.5, 0.1);
var lon = ee.List.sequence(-3.5, 1.5, 0.1);

var points = ee.FeatureCollection(
  ee.List.sequence(0, lat.size().subtract(1)).map(function(i) {
    var latVal = ee.Number(lat.get(ee.Number(i)));
    return ee.List.sequence(0, lon.size().subtract(1)).map(function(j) {
      var lonVal = ee.Number(lon.get(ee.Number(j)));
      return ee.Feature(ee.Geometry.Point([lonVal, latVal]), {
        'lat': latVal,
        'lon': lonVal
      });
    });
  }).flatten()
);

print('Created', points.size(), 'sample points');

// ============================================
// EXPORT FUNCTION FOR ONE YEAR
// ============================================

function exportYear(year) {
  var start = ee.Date.fromYMD(year, 1, 1);
  var end = ee.Date.fromYMD(year, 12, 31);

  // For each month, get predictors from previous month
  var months = ee.List.sequence(1, 12);

  var monthlyData = months.map(function(m) {
    var monthStart = ee.Date.fromYMD(year, m, 1);
    var monthEnd = monthStart.advance(1, 'month');
    var prevMonthStart = monthStart.advance(-30, 'day');

    // Get fire for this month
    var fire = mcd64.filterDate(monthStart, monthEnd).max();

    // Get predictors from previous 30 days
    var precip = chirps.filterDate(prevMonthStart, monthStart).sum();
    var soil = fldas.filterDate(prevMonthStart, monthStart).mean();
    var climate = terraclimate.filterDate(prevMonthStart, monthStart).mean();
    var ndvi = modis_ndvi.filterDate(prevMonthStart, monthStart).mean();
    var lai = modis_lai.filterDate(prevMonthStart, monthStart).mean();

    // Combine all predictors
    var image = ee.Image.cat([
      fire.rename('fire'),
      precip.rename('precip_30day'),
      soil.rename('soil_moisture'),
      climate.select('tmmx').rename('tmax'),
      climate.select('tmmn').rename('tmin'),
      climate.select('vpd').rename('vpd'),
      climate.select('pdsi').rename('pdsi'),
      ndvi.rename('ndvi'),
      lai.rename('lai'),
      srtm.rename('elevation'),
      slope.rename('slope')
    ]).float();

    // Sample at points
    return image.sampleRegions({
      collection: points,
      scale: 1000,
      geometries: false
    }).map(function(f) {
      return f.set({
        'year': year,
        'month': m,
        'date': monthStart.format('YYYY-MM-dd')
      });
    });
  });

  // Combine all months and export
  var yearData = ee.FeatureCollection(monthlyData).flatten();

  Export.table.toDrive({
    collection: yearData,
    description: 'ghana_fire_data_' + year,
    folder: 'ghana_wildfire',
    fileNamePrefix: 'ghana_' + year,
    fileFormat: 'CSV'
  });
}

// ============================================
// RUN FOR ALL YEARS
// ============================================

// Test with one year first
exportYear(2001);

print('✅ Script ready! Check the Tasks tab to run exports.');

// To run all years, uncomment:
// for (var y = 2001; y <= 2024; y++) {
//   exportYear(y);
// }
