Chart.defaults.font.family = "'Inter', sans-serif";
Chart.defaults.color = "#9297ba";

const COLORS = {
  blue: "#4f8cff",
  violet: "#9b6bff",
  grid: "rgba(255,255,255,0.06)",
  green: "#57d7a0"
};

let backtestChart = null;
let forecastChart = null;
let whatIfChart = null;

const loginView = document.getElementById("loginView");
const uploadView = document.getElementById("uploadView");
const dashboardView = document.getElementById("dashboardView");
const chatWidget = document.getElementById("chatWidget");


/* =========================================================
   GENERAL
   ========================================================= */

function showView(view) {
  [loginView, uploadView, dashboardView].forEach(v => {
    v.classList.add("hidden");
  });

  view.classList.remove("hidden");

  chatWidget.classList.toggle(
    "hidden",
    view !== dashboardView
  );
}


function goToDashboard() {
  showView(dashboardView);
  refreshAll();
}


function safeNumber(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}


/* =========================================================
   LOGIN
   ========================================================= */

document
  .getElementById("loginForm")
  .addEventListener("submit", (e) => {

    e.preventDefault();

    sessionStorage.setItem("loggedIn", "1");

    showView(uploadView);
  });


/* =========================================================
   UPLOAD
   ========================================================= */

function wireUpload() {

  const uploadBtn =
    document.getElementById("uploadBtn");

  const sampleBtn =
    document.getElementById("sampleBtn");

  const fileInput =
    document.getElementById("fileInput");

  const statusEl =
    document.getElementById("uploadStatus");


  uploadBtn.addEventListener(
    "click",
    async () => {

      if (!fileInput.files.length) {

        statusEl.textContent =
          "Choose a CSV or Excel file first.";

        statusEl.className =
          "upload-status err";

        return;
      }


      statusEl.textContent =
        "Analyzing your sales data…";

      statusEl.className =
        "upload-status";

      uploadBtn.disabled = true;


      const formData = new FormData();

      formData.append(
        "file",
        fileInput.files[0]
      );


      try {

        const res = await fetch(
          "/api/upload",
          {
            method: "POST",
            body: formData
          }
        );


        const data =
          await res.json();


        if (!res.ok) {

          statusEl.textContent =
            "Error: " +
            (
              data.error ||
              "Could not analyze the file."
            );

          statusEl.className =
            "upload-status err";

          return;
        }


        statusEl.textContent =
          `Loaded "${data.name}" — ${data.rows_used} usable rows.`;

        statusEl.className =
          "upload-status ok";


        sessionStorage.setItem(
          "hasData",
          "1"
        );


        goToDashboard();

      } catch (e) {

        statusEl.textContent =
          "Upload failed: " + e.message;

        statusEl.className =
          "upload-status err";

      } finally {

        uploadBtn.disabled = false;

      }

    }
  );


  sampleBtn.addEventListener(
    "click",
    async () => {

      statusEl.textContent =
        "Loading sample dataset…";

      statusEl.className =
        "upload-status";


      try {

        const res = await fetch(
          "/api/reset",
          {
            method: "POST"
          }
        );


        if (!res.ok) {
          throw new Error(
            "Sample data could not be loaded."
          );
        }


        sessionStorage.setItem(
          "hasData",
          "1"
        );


        goToDashboard();


      } catch (e) {

        statusEl.textContent =
          e.message;

        statusEl.className =
          "upload-status err";

      }

    }
  );
}


/* =========================================================
   NAVIGATION
   ========================================================= */

function wireNav() {

  document
    .getElementById("newUploadBtn")
    .addEventListener(
      "click",
      () => {

        showView(uploadView);

      }
    );


  document
    .querySelectorAll(".nav-tab")
    .forEach(tab => {

      tab.addEventListener(
        "click",
        () => {

          document
            .querySelectorAll(".nav-tab")
            .forEach(t =>
              t.classList.remove("active")
            );


          tab.classList.add("active");


          document
            .getElementById("tabOverview")
            .classList.toggle(
              "hidden",
              tab.dataset.tab !== "overview"
            );


          document
            .getElementById("tabForecast")
            .classList.toggle(
              "hidden",
              tab.dataset.tab !== "forecast"
            );

        }
      );

    });

}


/* =========================================================
   BACKTEST / REAL VS FORECAST
   ========================================================= */

async function loadBacktest() {

  const res = await fetch(
    "/api/backtest"
  );


  if (!res.ok) {
    throw new Error(
      "Unable to load model evaluation."
    );
  }


  const data =
    await res.json();


  const accuracy =
    safeNumber(
      data.metrics.accuracy
    );


  const typicalError =
    safeNumber(
      data.metrics.mae
    );


  const recent =
    safeNumber(
      data.recent_30d_avg
    );


  /*
   * BUSINESS-FRIENDLY SUMMARY
   */

  document
    .getElementById("accuracyValue")
    .textContent =
      `${accuracy.toFixed(2)}%`;


  document
    .getElementById("errorValue")
    .textContent =
      `${typicalError.toFixed(2)} units/day`;


  document
    .getElementById("recentSalesValue")
    .textContent =
      `${recent.toFixed(1)} units/day`;


  /*
   * ACTUAL VS PREDICTED CHART
   *
   * IMPORTANT:
   * These values come directly from:
   *
   * data.actual
   * data.predicted
   *
   * Nothing is manually changed,
   * smoothed or made artificially similar.
   */

  const ctx =
    document.getElementById(
      "backtestChart"
    );


  if (backtestChart) {
    backtestChart.destroy();
  }


  backtestChart =
    new Chart(
      ctx,
      {
        type: "line",

        data: {

          labels: data.dates,

          datasets: [

            {
              label: "Real sales",

              data: data.actual,

              borderColor:
                COLORS.blue,

              backgroundColor:
                "transparent",

              borderWidth: 2,

              pointRadius: 1.5,

              pointHoverRadius: 4,

              tension: 0,

              fill: false
            },


            {
              label: "Forecast",

              data: data.predicted,

              borderColor:
                COLORS.violet,

              backgroundColor:
                "transparent",

              borderWidth: 2,

              borderDash: [6, 4],

              pointRadius: 1.5,

              pointHoverRadius: 4,

              tension: 0,

              fill: false
            }

          ]

        },


        options: {

          responsive: true,

          maintainAspectRatio: false,


          interaction: {
            mode: "index",
            intersect: false
          },


          plugins: {

            legend: {
              display: false
            },


            tooltip: {

              callbacks: {

                title: function(context) {

                  if (!context.length) {
                    return "";
                  }

                  return `Date: ${context[0].label}`;

                },


                label: function(context) {

                  return (
                    `${context.dataset.label}: ` +
                    `${Number(context.raw).toFixed(1)} units`
                  );

                }

              }

            }

          },


          scales: {

            x: {

              grid: {
                color: COLORS.grid
              },

              ticks: {

                maxTicksLimit: 10,

                autoSkip: true,

                maxRotation: 0,

                minRotation: 0

              },

              title: {

                display: true,

                text: "Date"

              }

            },


            y: {

              beginAtZero: false,

              grid: {
                color: COLORS.grid
              },

              title: {

                display: true,

                text: "Sales units"

              },

              ticks: {

                callback: value =>
                  `${value}`

              }

            }

          }

        }

      }
    );

}


/* =========================================================
   FORECAST
   ========================================================= */

async function runForecast(days) {

  const btn =
    document.getElementById(
      "forecastBtn"
    );


  btn.disabled = true;

  btn.textContent =
    "Running…";


  try {

    const cleanDays =
      Math.max(
        1,
        Math.min(
          60,
          parseInt(days, 10) || 14
        )
      );


    const res =
      await fetch(
        `/api/forecast?days=${cleanDays}`
      );


    if (!res.ok) {

      throw new Error(
        "Forecast could not be generated."
      );

    }


    const data =
      await res.json();


    const labels =
      data.forecast.map(
        r => r.date
      );


    const values =
      data.forecast.map(
        r => r.predicted_sales
      );


    const ctx =
      document.getElementById(
        "forecastChart"
      );


    if (forecastChart) {
      forecastChart.destroy();
    }


    forecastChart =
      new Chart(
        ctx,
        {

          type: "line",

          data: {

            labels,

            datasets: [

              {

                label:
                  "Expected daily sales",

                data: values,

                borderColor:
                  COLORS.violet,

                backgroundColor:
                  "rgba(155,107,255,0.10)",

                borderWidth: 2,

                pointRadius: 3,

                pointBackgroundColor:
                  COLORS.violet,

                fill: true,

                tension: 0

              }

            ]

          },


          options: {

            responsive: true,

            maintainAspectRatio: false,


            interaction: {

              mode: "index",

              intersect: false

            },


            plugins: {

              legend: {
                display: false
              },


              tooltip: {

                callbacks: {

                  label: context =>
                    `Expected sales: ` +
                    `${Number(context.raw).toFixed(1)} units`

                }

              }

            },


            scales: {

              x: {

                grid: {
                  color: COLORS.grid
                },

                ticks: {
                  maxTicksLimit: 10
                },

                title: {

                  display: true,

                  text: "Date"

                }

              },


              y: {

                grid: {
                  color: COLORS.grid
                },

                title: {

                  display: true,

                  text: "Expected sales units"

                }

              }

            }

          }

        }
      );


    /*
     * FORECAST TABLE
     */

    const rowsEl =
      document.getElementById(
        "receiptRows"
      );


    rowsEl.innerHTML =
      data.forecast
        .map(
          r => `

            <div class="receipt-row">

              <span class="r-date">
                ${r.date}
              </span>

              <span class="r-val">
                ${Number(
                  r.predicted_sales
                ).toFixed(1)}
                units
              </span>

            </div>

          `
        )
        .join("");


  } finally {

    btn.disabled = false;

    btn.textContent =
      "Run forecast";

  }

}


/* =========================================================
   PDF EXPORT
   ========================================================= */

function wirePdfExport() {

  document
    .getElementById("pdfBtn")
    .addEventListener(
      "click",
      () => {

        const days =
          Math.max(
            1,
            Math.min(
              60,
              parseInt(
                document
                  .getElementById(
                    "daysInput"
                  )
                  .value,
                10
              ) || 14
            )
          );


        window.location.href =
          `/api/export-pdf?days=${days}`;

      }
    );

}


/* =========================================================
   WHAT-IF SIMULATOR
   ========================================================= */

function wireWhatIf() {

  const promo =
    document.getElementById(
      "simPromo"
    );


  const price =
    document.getElementById(
      "simPrice"
    );


  const promoLabel =
    document.getElementById(
      "simPromoLabel"
    );


  const priceLabel =
    document.getElementById(
      "simPriceLabel"
    );


  const button =
    document.getElementById(
      "simRunBtn"
    );


  const result =
    document.getElementById(
      "simResult"
    );


  const promoNames = {

    "0":
      "No promotion",

    "1":
      "Standard promotion",

    "2":
      "Mega promotion"

  };


  promo.addEventListener(
    "change",
    () => {

      promoLabel.textContent =
        promoNames[
          promo.value
        ];

    }
  );


  price.addEventListener(
    "input",
    () => {

      const v =
        Number(price.value);


      priceLabel.textContent =
        `${v > 0 ? "+" : ""}${v}%`;

    }
  );


  button.addEventListener(
    "click",
    async () => {

      button.disabled = true;

      button.textContent =
        "Simulating…";


      result.textContent =
        "Comparing the scenario with the normal forecast…";


      try {

        const params =
          new URLSearchParams({

            days: "14",

            promo:
              promo.value,

            price_change:
              price.value

          });


        const res =
          await fetch(
            `/api/what-if?${params.toString()}`
          );


        const data =
          await res.json();


        if (!res.ok) {

          throw new Error(
            data.error ||
            "Scenario could not be generated."
          );

        }


        const labels =
          data.baseline.map(
            r => r.date
          );


        const baseValues =
          data.baseline.map(
            r => r.predicted_sales
          );


        const scenarioValues =
          data.scenario.map(
            r => r.predicted_sales
          );


        const ctx =
          document.getElementById(
            "whatIfChart"
          );


        if (whatIfChart) {
          whatIfChart.destroy();
        }


        whatIfChart =
          new Chart(
            ctx,
            {

              type: "line",

              data: {

                labels,

                datasets: [

                  {

                    label:
                      "Normal forecast",

                    data:
                      baseValues,

                    borderColor:
                      COLORS.blue,

                    borderWidth: 2,

                    pointRadius: 2,

                    tension: 0

                  },


                  {

                    label:
                      "What-if scenario",

                    data:
                      scenarioValues,

                    borderColor:
                      COLORS.violet,

                    borderDash:
                      [5, 4],

                    borderWidth: 2,

                    pointRadius: 2,

                    tension: 0

                  }

                ]

              },


              options: {

                responsive: true,

                maintainAspectRatio: false,


                interaction: {

                  mode: "index",

                  intersect: false

                },


                plugins: {

                  legend: {

                    display: true,

                    labels: {

                      color:
                        "#9297ba",

                      boxWidth: 12

                    }

                  },


                  tooltip: {

                    callbacks: {

                      label:
                        context =>
                          `${context.dataset.label}: ` +
                          `${Number(
                            context.raw
                          ).toFixed(1)} units`

                    }

                  }

                },


                scales: {

                  x: {

                    grid: {
                      color: COLORS.grid
                    },

                    ticks: {
                      maxTicksLimit: 8
                    }

                  },


                  y: {

                    grid: {
                      color: COLORS.grid
                    },

                    title: {

                      display: true,

                      text:
                        "Expected sales units"

                    }

                  }

                }

              }

            }
          );


        /*
         * BUSINESS-FRIENDLY RESULT
         */

        const change =
          Number(
            data.summary.change_units
          );


        const changePercent =
          Number(
            data.summary.change_percent
          );


        const cls =
          change >= 0
            ? "positive"
            : "negative";


        const sign =
          change >= 0
            ? "+"
            : "";


        result.innerHTML = `

          <strong>
            Scenario result
          </strong>

          <br>

          Normal expected sales:
          <strong>
            ${Number(
              data.summary.baseline_total
            ).toFixed(1)}
            units
          </strong>

          <br>

          Expected sales with this scenario:
          <strong>
            ${Number(
              data.summary.scenario_total
            ).toFixed(1)}
            units
          </strong>

          <br>

          Estimated change:
          <strong class="${cls}">
            ${sign}${change.toFixed(1)}
            units
            (${sign}${changePercent.toFixed(1)}%)
          </strong>

          <br><br>

          <small>
            This is a model-based estimate,
            not a guaranteed business result.
          </small>

        `;


      } catch (e) {

        result.textContent =
          e.message;

      } finally {

        button.disabled = false;

        button.textContent =
          "Run what-if scenario";

      }

    }
  );

}


/* =========================================================
   CHAT ASSISTANT
   ========================================================= */

function wireChat() {

  const toggle =
    document.getElementById(
      "chatToggle"
    );


  const panel =
    document.getElementById(
      "chatPanel"
    );


  const closeBtn =
    document.getElementById(
      "chatClose"
    );


  const input =
    document.getElementById(
      "chatInput"
    );


  const sendBtn =
    document.getElementById(
      "chatSend"
    );


  const messages =
    document.getElementById(
      "chatMessages"
    );


  toggle.addEventListener(
    "click",
    () =>
      panel.classList.toggle(
        "hidden"
      )
  );


  closeBtn.addEventListener(
    "click",
    () =>
      panel.classList.add(
        "hidden"
      )
  );


  function addMessage(
    text,
    who,
    extraClass = ""
  ) {

    const div =
      document.createElement(
        "div"
      );


    div.className =
      `chat-msg ${who} ${extraClass}`.trim();


    div.textContent =
      text;


    messages.appendChild(div);


    messages.scrollTop =
      messages.scrollHeight;


    return div;

  }


  async function send(
    customText = null
  ) {

    const text =
      (
        customText ??
        input.value
      ).trim();


    if (!text) {
      return;
    }


    addMessage(
      text,
      "user"
    );


    input.value = "";


    sendBtn.disabled = true;


    const typing =
      addMessage(
        "Thinking…",
        "bot",
        "typing"
      );


    try {

      const res =
        await fetch(
          "/api/chat",
          {

            method: "POST",

            headers: {
              "Content-Type":
                "application/json"
            },

            body:
              JSON.stringify({
                message: text
              })

          }
        );


      const data =
        await res.json();


      typing.remove();


      addMessage(
        data.reply ||
        "I could not prepare an answer right now.",
        "bot"
      );


    } catch (e) {

      typing.remove();


      addMessage(
        "I couldn't reach the assistant. Please try again.",
        "bot"
      );

    } finally {

      sendBtn.disabled = false;

      input.focus();

    }

  }


  sendBtn.addEventListener(
    "click",
    () => send()
  );


  input.addEventListener(
    "keydown",
    e => {

      if (e.key === "Enter") {
        send();
      }

    }
  );


  document
    .querySelectorAll(
      ".chat-suggestion"
    )
    .forEach(btn => {

      btn.addEventListener(
        "click",
        () =>
          send(
            btn.dataset.question
          )
      );

    });

}


/* =========================================================
   REFRESH DASHBOARD
   ========================================================= */

async function refreshAll() {

  try {

    const [
      backtestResponse,
      historyResponse
    ] = await Promise.all([

      fetch("/api/backtest"),

      fetch("/api/history")

    ]);


    if (
      !backtestResponse.ok ||
      !historyResponse.ok
    ) {

      throw new Error(
        "Dashboard data could not be loaded."
      );

    }


    const bt =
      await backtestResponse.json();


    const hist =
      await historyResponse.json();


    /*
     * Update business-friendly numbers.
     */

    document
      .getElementById(
        "accuracyValue"
      )
      .textContent =
        `${safeNumber(
          bt.metrics.accuracy
        ).toFixed(2)}%`;


    document
      .getElementById(
        "errorValue"
      )
      .textContent =
        `${safeNumber(
          bt.metrics.mae
        ).toFixed(2)} units/day`;


    document
      .getElementById(
        "recentSalesValue"
      )
      .textContent =
        `${safeNumber(
          bt.recent_30d_avg
        ).toFixed(1)} units/day`;


    document
      .getElementById(
        "datasetName"
      )
      .textContent =
        hist.dataset_name;


    /*
     * Load forecast.
     */

    await runForecast(
      parseInt(
        document
          .getElementById(
            "daysInput"
          )
          .value,
        10
      ) || 14
    );


    /*
     * Load actual vs predicted.
     */

    await loadBacktest();


  } catch (e) {

    console.error(
      "Dashboard refresh error:",
      e
    );

  }

}


/* =========================================================
   BOOT
   ========================================================= */

document.addEventListener(
  "DOMContentLoaded",
  () => {

    wireUpload();

    wireNav();

    wirePdfExport();

    wireChat();

    wireWhatIf();


    const daysRange =
      document.getElementById(
        "daysRange"
      );


    const daysInput =
      document.getElementById(
        "daysInput"
      );


    const forecastBtn =
      document.getElementById(
        "forecastBtn"
      );


    daysRange.addEventListener(
      "input",
      () => {

        daysInput.value =
          daysRange.value;

      }
    );


    daysInput.addEventListener(
      "input",
      () => {

        const v =
          Math.max(
            1,
            Math.min(
              60,
              parseInt(
                daysInput.value,
                10
              ) || 1
            )
          );


        daysRange.value =
          v;

      }
    );


    forecastBtn.addEventListener(
      "click",
      () => {

        runForecast(
          parseInt(
            daysInput.value,
            10
          ) || 14
        );

      }
    );


    /*
     * Restore previous session.
     */

    if (
      sessionStorage.getItem(
        "hasData"
      ) === "1"
    ) {

      goToDashboard();

    } else if (
      sessionStorage.getItem(
        "loggedIn"
      ) === "1"
    ) {

      showView(
        uploadView
      );

    } else {

      showView(
        loginView
      );

    }

  }
);