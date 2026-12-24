/* Chip layouts, in millimetres from the top left. kind: "core" | "graphics" | "other".
   sheet (W/K) = how easily heat spreads sideways; contact (W/m2/K) = how easily it passes to the cooler. */
const LAPTOP_COOLING = { air: 25, resistance: 2.5 };
const PRESETS = [
  {
    id: "ultra7-155u",
    name: "Intel Core Ultra 7 155U (2023 laptop chip)",
    note: "Positions read from die photos annotated by enthusiasts, so labels could be wrong. The real chip is several pieces of silicon side by side; here they are treated as one. Starting watts are our guess for a 15 W load.",
    limit: 110,
    chip: { width: 23.1, height: 11.5, sheet: 0.045, contact: 22000 },
    cooling: LAPTOP_COOLING,
    blocks: [
      { name: "P-core 0", kind: "core", x: 4.84, y: 0.34, w: 1.74, h: 3.0, watts: 3.2 },
      { name: "P-core 1", kind: "core", x: 4.84, y: 5.17, w: 1.74, h: 3.0, watts: 3.2 },
      { name: "E-cores 2 to 5", kind: "core", sensors: ["E-core 2", "E-core 3", "E-core 4", "E-core 5"], x: 6.8, y: 0.48, w: 2.45, h: 2.26, watts: 1.6 },
      { name: "E-cores 6 to 9", kind: "core", sensors: ["E-core 6", "E-core 7", "E-core 8", "E-core 9"], x: 6.8, y: 5.77, w: 2.45, h: 2.26, watts: 1.6 },
      { name: "Cache", kind: "other", x: 4.88, y: 3.35, w: 3.43, h: 1.81, watts: 0.8 },
      { name: "Low-power cores", kind: "other", x: 10.06, y: 1.21, w: 2.45, h: 1.21, watts: 0.3 },
      { name: "Memory", kind: "other", x: 12.53, y: 1.2, w: 1.67, h: 2.28, watts: 0.8 },
      { name: "AI engine", kind: "other", x: 14.21, y: 1.19, w: 2.96, h: 2.37, watts: 0.1 },
      { name: "Video", kind: "other", x: 12.73, y: 4.11, w: 4.87, h: 3.36, watts: 0.2 },
      { name: "Display", kind: "other", x: 9.45, y: 6.6, w: 1.94, h: 4.43, watts: 0.6 },
      { name: "Graphics", kind: "graphics", x: 18.62, y: 0.55, w: 4.1, h: 10.22, watts: 1.5 },
      { name: "Input and output", kind: "other", x: 0.05, y: 8.28, w: 9.3, h: 2.8, watts: 0.5 },
    ],
  },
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
