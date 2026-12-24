/* Chip layouts, in millimetres from the top left. kind: "core" | "graphics" | "other".
   sheet (W/K) = how easily heat spreads sideways; contact (W/m2/K) = how easily it passes to the cooler. */
const LAPTOP_COOLING = { air: 25, resistance: 2.5 };
const PRESETS = [
  {
    id: "i7-8650u",
    name: "Intel Core i7-8650U (2017 laptop chip)",
    note: "Block positions read from a published layout, good to about half a millimetre. Watts are published estimates for a moderate load.",
    chip: { width: 13.6, height: 9.1, sheet: 0.05, contact: 22000 },
    cooling: LAPTOP_COOLING,
    blocks: [
      { name: "Core 0", kind: "core", x: 2.73, y: 0.05, w: 2.27, h: 3.8, watts: 2.4 },
      { name: "Core 1", kind: "core", x: 2.73, y: 4.8, w: 2.27, h: 3.7, watts: 2.4 },
      { name: "Core 2", kind: "core", x: 5.54, y: 0.05, w: 2.25, h: 3.8, watts: 2.4 },
      { name: "Core 3", kind: "core", x: 5.54, y: 4.8, w: 2.25, h: 3.7, watts: 2.4 },
      { name: "Ring and cache", kind: "other", x: 2.42, y: 3.86, w: 5.68, h: 0.93, watts: 2.3 },
      { name: "System agent", kind: "other", x: 0.1, y: 0.05, w: 2.3, h: 8.45, watts: 0.7 },
      { name: "Graphics", kind: "graphics", x: 8.12, y: 0.05, w: 5.4, h: 8.45, watts: 0.6 },
    ],
  },
];
