/* SafePay - interaksi sisi klien */
(function () {
  "use strict";

  // Pesan flash hilang otomatis (kecuali error).
  document.querySelectorAll(".flash-success").forEach(function (el) {
    setTimeout(function () {
      el.style.transition = "opacity .4s";
      el.style.opacity = "0";
      setTimeout(function () { el.remove(); }, 400);
    }, 5000);
  });

  // Konfirmasi sebelum menghapus riwayat.
  document.querySelectorAll("form[data-confirm]").forEach(function (form) {
    form.addEventListener("submit", function (e) {
      if (!window.confirm(form.dataset.confirm)) e.preventDefault();
    });
  });

  // Halaman upload: nama file, drag & drop, dan status loading.
  var form = document.getElementById("upload-form");
  if (!form) return;

  var input = document.getElementById("file");
  var dropzone = document.getElementById("dropzone");
  var fileName = document.getElementById("file-name");
  var button = document.getElementById("submit-btn");

  function formatSize(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  }

  function showFile() {
    if (input.files && input.files.length) {
      var f = input.files[0];
      fileName.textContent = f.name + " (" + formatSize(f.size) + ")";
    } else {
      fileName.textContent = "";
    }
  }

  input.addEventListener("change", showFile);

  ["dragenter", "dragover"].forEach(function (type) {
    dropzone.addEventListener(type, function (e) {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach(function (type) {
    dropzone.addEventListener(type, function (e) {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", function (e) {
    if (e.dataTransfer && e.dataTransfer.files.length) {
      input.files = e.dataTransfer.files;
      showFile();
    }
  });

  form.addEventListener("submit", function () {
    if (!input.files.length) return;
    button.disabled = true;
    button.querySelector(".spinner").hidden = false;
    button.querySelector(".btn-text").textContent = "Menganalisis...";
  });
})();
