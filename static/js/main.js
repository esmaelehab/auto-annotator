// Entry point: wires modules together, exposes the handlers used by inline
// HTML attributes onto `window`, and boots the app.
import { render } from "./render.js";
import * as directory from "./directory.js";
import * as backends from "./backends.js";
import * as categories from "./categories.js";
import * as inference from "./inference.js";
import * as classfilter from "./classfilter.js";
import * as annotations from "./annotations.js";
import * as images from "./images.js";
import * as sam from "./sam.js";
import { initCanvasInput } from "./input.js";
import { initShortcuts } from "./shortcuts.js";

// Inline onclick/onchange/onkeydown attributes call bare names, so the handlers
// must live on window even though they are defined inside ES modules.
Object.assign(window, {
  render,
  loadDirectory: directory.loadDirectory,
  navigate: directory.navigate,
  navigateToAnnotated: directory.navigateToAnnotated,
  jumpToImage: directory.jumpToImage,
  searchByName: directory.searchByName,
  onFormatChange: backends.onFormatChange,
  onBackendChange: backends.onBackendChange,
  updateConfValue: backends.updateConfValue,
  showClassModal: categories.showClassModal,
  hideClassModal: categories.hideClassModal,
  saveClasses: categories.saveClasses,
  startInference: inference.startInference,
  toggleClassFilter: classfilter.toggleClassFilter,
  deleteByClass: classfilter.deleteByClass,
  cfToggleAll: classfilter.cfToggleAll,
  cfUpdateBtn: classfilter.cfUpdateBtn,
  deleteBbox: annotations.deleteBbox,
  selectBbox: annotations.selectBbox,
  reclassBbox: annotations.reclassBbox,
  deleteCurrentImage: images.deleteCurrentImage,
  moveCurrentImage: images.moveCurrentImage,
  toggleSamMode: sam.toggleSamMode,
  setSamAuto: sam.setSamAuto,
  setSamMulti: sam.setSamMulti,
});

function boot() {
  document.getElementById("promptInput").value =
    'Detect all people in this image. For each person, output exactly ONE bounding box ' +
    'that tightly covers their full body. Do NOT output multiple boxes for the same person. ' +
    'Do NOT output overlapping boxes. Output a JSON array only.\n' +
    'Format: [{"bbox_2d": [x1,y1,x2,y2], "label": "person"}, ...]\n' +
    'Coordinates are normalized 0-1000. If no people are visible, output: []';

  const storedMoveTarget = localStorage.getItem("autoAnnotator_moveTarget");
  if (storedMoveTarget) {
    document.getElementById("moveTarget").value = storedMoveTarget;
  }
  document.getElementById("moveTarget").addEventListener("change", (e) => {
    localStorage.setItem("autoAnnotator_moveTarget", e.target.value);
  });

  const storedCocoPath = localStorage.getItem("autoAnnotator_cocoPath");
  if (storedCocoPath) {
    document.getElementById("cocoPath").value = storedCocoPath;
  }

  initCanvasInput();
  initShortcuts();

  backends.checkBackends();
  backends.updateBackendUI();
  sam.initSam();
}

boot();
