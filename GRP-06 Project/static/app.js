(() => {
    const root = document.documentElement;
    const storageKey = "av-theme";
    const themeToggle = document.getElementById("themeToggle");
    const themeToggleIcon = document.getElementById("themeToggleIcon");
    const themeToggleLabel = document.getElementById("themeToggleLabel");
    const menuToggle = document.getElementById("menuToggle");
    const siteNav = document.getElementById("siteNav");

    const applyTheme = (theme) => {
        const normalizedTheme = theme === "day" ? "day" : "night";
        root.setAttribute("data-theme", normalizedTheme);

        if (themeToggleIcon) {
            themeToggleIcon.textContent = normalizedTheme === "day" ? "N" : "D";
        }
        if (themeToggleLabel) {
            themeToggleLabel.textContent = normalizedTheme === "day" ? "Night Mode" : "Day Mode";
        }
    };

    const savedTheme = localStorage.getItem(storageKey);
    applyTheme(savedTheme || "night");

    if (themeToggle) {
        themeToggle.addEventListener("click", () => {
            const nextTheme = root.getAttribute("data-theme") === "day" ? "night" : "day";
            localStorage.setItem(storageKey, nextTheme);
            applyTheme(nextTheme);
        });
    }

    if (menuToggle && siteNav) {
        menuToggle.addEventListener("click", () => {
            const isOpen = siteNav.classList.toggle("nav-open");
            menuToggle.setAttribute("aria-expanded", String(isOpen));
        });

        siteNav.querySelectorAll("a").forEach((link) => {
            link.addEventListener("click", () => {
                siteNav.classList.remove("nav-open");
                menuToggle.setAttribute("aria-expanded", "false");
            });
        });

        window.addEventListener("resize", () => {
            if (window.innerWidth > 720) {
                siteNav.classList.remove("nav-open");
                menuToggle.setAttribute("aria-expanded", "false");
            }
        });
    }
})();

(() => {
    const fileInput = document.getElementById("receipt");
    const smartAssistant = document.getElementById("smartAssistant");
    const selectedPreview = document.getElementById("selectedPreview");
    const readinessScore = document.getElementById("readinessScore");
    const qualityLabel = document.getElementById("qualityLabel");
    const fileMeta = document.getElementById("fileMeta");
    const assistantHints = document.getElementById("assistantHints");
    const submitButton = document.getElementById("submitReceiptButton");

    if (!fileInput || !smartAssistant || !selectedPreview) {
        return;
    }

    const resetAssistant = () => {
        smartAssistant.hidden = true;
        selectedPreview.hidden = true;
        selectedPreview.removeAttribute("src");
        readinessScore.textContent = "0%";
        qualityLabel.textContent = "Waiting";
        fileMeta.textContent = "No file selected";
        assistantHints.innerHTML = "";
        if (submitButton) {
            submitButton.disabled = false;
        }
    };

    const renderHints = (hints) => {
        assistantHints.innerHTML = "";
        hints.forEach((hint) => {
            const item = document.createElement("li");
            item.textContent = hint;
            assistantHints.appendChild(item);
        });
    };

    const scoreDimensions = (width, height) => {
        const shortestSide = Math.min(width, height);
        if (shortestSide >= 1000) {
            return 35;
        }
        if (shortestSide >= 700) {
            return 26;
        }
        if (shortestSide >= 450) {
            return 16;
        }
        return 6;
    };

    const scoreAspectRatio = (width, height) => {
        const ratio = width / Math.max(height, 1);
        if (ratio >= 0.55 && ratio <= 0.9) {
            return 20;
        }
        if (ratio >= 0.4 && ratio <= 1.2) {
            return 12;
        }
        return 4;
    };

    const scoreFileSize = (fileSizeBytes) => {
        const fileSizeMb = fileSizeBytes / (1024 * 1024);
        if (fileSizeMb >= 0.3 && fileSizeMb <= 4.5) {
            return 20;
        }
        if (fileSizeMb < 0.3) {
            return 8;
        }
        return 12;
    };

    const estimateBrightness = (context, width, height) => {
        const sampleWidth = 40;
        const sampleHeight = Math.max(1, Math.round((height / Math.max(width, 1)) * sampleWidth));
        const { data } = context.getImageData(0, 0, sampleWidth, sampleHeight);
        let total = 0;

        for (let index = 0; index < data.length; index += 4) {
            total += (data[index] + data[index + 1] + data[index + 2]) / 3;
        }

        const pixelCount = data.length / 4 || 1;
        return total / pixelCount;
    };

    const classifyQuality = (score) => {
        if (score >= 80) {
            return "High";
        }
        if (score >= 55) {
            return "Medium";
        }
        return "Low";
    };

    const analyzeFile = (file) => {
        const imageUrl = URL.createObjectURL(file);
        const image = new Image();

        image.onload = () => {
            const canvas = document.createElement("canvas");
            const width = image.naturalWidth || image.width;
            const height = image.naturalHeight || image.height;

            canvas.width = 40;
            canvas.height = Math.max(1, Math.round((height / Math.max(width, 1)) * 40));

            const context = canvas.getContext("2d", { willReadFrequently: true });
            context.drawImage(image, 0, 0, canvas.width, canvas.height);

            const brightness = estimateBrightness(context, width, height);
            const brightnessScore = brightness >= 90 && brightness <= 210 ? 25 : brightness >= 60 && brightness <= 230 ? 15 : 6;
            const totalScore = Math.min(
                100,
                scoreDimensions(width, height) + scoreAspectRatio(width, height) + scoreFileSize(file.size) + brightnessScore
            );

            const hints = [];
            if (Math.min(width, height) < 700) {
                hints.push("Use a higher-resolution image so OCR can read the text more reliably.");
            } else {
                hints.push("Image resolution looks strong enough for OCR.");
            }

            if (brightness < 90) {
                hints.push("The image looks dark. Try better lighting or increase screen brightness.");
            } else if (brightness > 210) {
                hints.push("The image looks very bright. Avoid glare on the receipt surface.");
            } else {
                hints.push("Brightness looks balanced for text extraction.");
            }

            if (file.size < 300 * 1024) {
                hints.push("This file is quite small, which can mean compression artifacts.");
            } else if (file.size > 4.5 * 1024 * 1024) {
                hints.push("The image is large but still acceptable. Upload may take a bit longer.");
            } else {
                hints.push("File size is in a good range for upload and OCR.");
            }

            if (submitButton) {
                submitButton.disabled = totalScore < 25;
            }

            smartAssistant.hidden = false;
            selectedPreview.hidden = false;
            selectedPreview.src = imageUrl;
            readinessScore.textContent = `${totalScore}%`;
            qualityLabel.textContent = classifyQuality(totalScore);
            fileMeta.textContent = `${width} x ${height}px | ${(file.size / 1024 / 1024).toFixed(2)} MB`;
            renderHints(hints);
        };

        image.onerror = () => {
            resetAssistant();
        };

        image.src = imageUrl;
    };

    fileInput.addEventListener("change", () => {
        const [file] = fileInput.files;
        if (!file) {
            resetAssistant();
            return;
        }
        analyzeFile(file);
    });
})();
