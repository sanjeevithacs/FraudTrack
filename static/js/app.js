document.addEventListener("DOMContentLoaded", () => {
  const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
  tooltipTriggerList.forEach((tooltipTriggerEl) => {
    new bootstrap.Tooltip(tooltipTriggerEl);
  });

  const predictionForm = document.getElementById("prediction-form");
  const resultContent = document.getElementById("result-content");
  const sampleBtn = document.getElementById("sample-btn");

  if (sampleBtn && predictionForm) {
    sampleBtn.addEventListener("click", () => {
      predictionForm.months_as_customer.value = 328;
      predictionForm.age.value = 48;
      predictionForm.policy_state.value = "OH";
      predictionForm.policy_csl.value = "250/500";
      predictionForm.policy_deductable.value = 1000;
      predictionForm.policy_annual_premium.value = 1406.91;
      predictionForm.umbrella_limit.value = 0;
      predictionForm.insured_sex.value = "MALE";
      predictionForm.insured_education_level.value = "MD";
      predictionForm.insured_occupation.value = "craft-repair";
      predictionForm.insured_hobbies.value = "sleeping";
      predictionForm.insured_relationship.value = "husband";
      predictionForm.capital_gains.value = 53300;
      predictionForm.capital_loss.value = 0;
      predictionForm.incident_date.value = "2015-01-25";
      predictionForm.incident_type.value = "Single Vehicle Collision";
      predictionForm.collision_type.value = "Side Collision";
      predictionForm.incident_severity.value = "Major Damage";
      predictionForm.authorities_contacted.value = "Police";
      predictionForm.incident_state.value = "SC";
      predictionForm.incident_city.value = "Columbus";
      predictionForm.incident_hour_of_the_day.value = 5;
      predictionForm.number_of_vehicles_involved.value = 1;
      predictionForm.property_damage.value = "YES";
      predictionForm.bodily_injuries.value = 1;
      predictionForm.witnesses.value = 2;
      predictionForm.police_report_available.value = "YES";
      predictionForm.total_claim_amount.value = 71610;
      predictionForm.injury_claim.value = 6510;
      predictionForm.property_claim.value = 13020;
      predictionForm.vehicle_claim.value = 52080;
      predictionForm.auto_make.value = "Saab";
      predictionForm.auto_model.value = "92x";
      predictionForm.auto_year.value = 2004;
    });
  }

  if (predictionForm && resultContent) {
    predictionForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      resultContent.innerHTML = "Running prediction...";

      const payload = {
        months_as_customer: predictionForm.months_as_customer.value,
        age: predictionForm.age.value,
        policy_state: predictionForm.policy_state.value,
        policy_csl: predictionForm.policy_csl.value,
        policy_deductable: predictionForm.policy_deductable.value,
        policy_annual_premium: predictionForm.policy_annual_premium.value,
        umbrella_limit: predictionForm.umbrella_limit.value,
        insured_sex: predictionForm.insured_sex.value,
        insured_education_level: predictionForm.insured_education_level.value,
        insured_occupation: predictionForm.insured_occupation.value,
        insured_hobbies: predictionForm.insured_hobbies.value,
        insured_relationship: predictionForm.insured_relationship.value,
        capital_gains: predictionForm.capital_gains.value,
        capital_loss: predictionForm.capital_loss.value,
        incident_date: predictionForm.incident_date.value,
        incident_type: predictionForm.incident_type.value,
        collision_type: predictionForm.collision_type.value,
        incident_severity: predictionForm.incident_severity.value,
        authorities_contacted: predictionForm.authorities_contacted.value,
        incident_state: predictionForm.incident_state.value,
        incident_city: predictionForm.incident_city.value,
        incident_hour_of_the_day: predictionForm.incident_hour_of_the_day.value,
        number_of_vehicles_involved: predictionForm.number_of_vehicles_involved.value,
        property_damage: predictionForm.property_damage.value,
        bodily_injuries: predictionForm.bodily_injuries.value,
        witnesses: predictionForm.witnesses.value,
        police_report_available: predictionForm.police_report_available.value,
        total_claim_amount: predictionForm.total_claim_amount.value,
        injury_claim: predictionForm.injury_claim.value,
        property_claim: predictionForm.property_claim.value,
        vehicle_claim: predictionForm.vehicle_claim.value,
        auto_make: predictionForm.auto_make.value,
        auto_model: predictionForm.auto_model.value,
        auto_year: predictionForm.auto_year.value,
      };

      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const data = await response.json();
      if (data.error) {
        resultContent.innerHTML = `<span class="text-danger">${data.error}</span>`;
        return;
      }

      const icon = data.label === "Fraudulent" ? "bi-x-circle text-danger" : "bi-check-circle text-success";
      const alertMsg = data.alert ? "<span class='badge bg-danger ms-2'>High Risk Alert</span>" : "";

      resultContent.innerHTML = `
        <div class="d-flex align-items-center gap-2 mb-2">
          <i class="bi ${icon} fs-4"></i>
          <h4 class="mb-0">${data.label}</h4>
          ${alertMsg}
        </div>
        <div class="text-muted">Probability score: <strong>${data.probability}</strong></div>
        <div class="mt-2 small">${data.explanation}</div>
      `;
    });
  }

  const uploadForm = document.getElementById("upload-form");
  if (uploadForm) {
    uploadForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      const formData = new FormData(uploadForm);
      const response = await fetch("/upload", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        resultContent.innerHTML = "<span class='text-danger'>Upload failed. Please check your CSV.</span>";
        return;
      }

      const blob = await response.blob();
      const url = window.URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "fraud_predictions.csv";
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(url);
    });
  }

  const pieCanvas = document.getElementById("pieChart");
  const lineCanvas = document.getElementById("lineChart");
  const barCanvas = document.getElementById("barChart");
  const highRiskCount = document.getElementById("highRiskCount");
  const metricsTable = document.querySelector("#metrics-table tbody");
  const bestModelBadge = document.getElementById("bestModel");

  if (pieCanvas && lineCanvas && barCanvas) {
    fetch("/dashboard-data")
      .then((res) => res.json())
      .then((data) => {
        const pieLabels = data.pie.map((item) => item.predicted_label);
        const pieValues = data.pie.map((item) => item.count);

        new Chart(pieCanvas, {
          type: "pie",
          data: {
            labels: pieLabels,
            datasets: [
              {
                data: pieValues,
                backgroundColor: ["#81c784", "#e57373"],
              },
            ],
          },
        });

        new Chart(lineCanvas, {
          type: "line",
          data: {
            labels: data.time.map((item) => item.month),
            datasets: [
              {
                label: "Claims",
                data: data.time.map((item) => item.count),
                borderColor: "#1565c0",
                backgroundColor: "rgba(21, 101, 192, 0.15)",
                fill: true,
                tension: 0.4,
              },
            ],
          },
          options: {
            scales: {
              y: { beginAtZero: true },
            },
          },
        });

        new Chart(barCanvas, {
          type: "bar",
          data: {
            labels: data.feature_importance.map((item) =>
              item.feature.replace("cat__", "").replace("num__", "")
            ),
            datasets: [
              {
                label: "Importance",
                data: data.feature_importance.map((item) => item.importance),
                backgroundColor: "#90caf9",
              },
            ],
          },
          options: {
            indexAxis: "y",
            scales: {
              x: { beginAtZero: true },
            },
          },
        });

        if (highRiskCount) {
          highRiskCount.textContent = data.high_risk;
        }

        if (metricsTable) {
          metricsTable.innerHTML = "";
          Object.entries(data.metrics || {}).forEach(([modelName, metrics]) => {
            const row = document.createElement("tr");
            row.innerHTML = `
              <td>${modelName}</td>
              <td>${metrics.accuracy.toFixed(2)}</td>
              <td>${metrics.precision.toFixed(2)}</td>
              <td>${metrics.recall.toFixed(2)}</td>
              <td>${metrics.f1.toFixed(2)}</td>
            `;
            metricsTable.appendChild(row);
          });
        }

        if (bestModelBadge && data.best_model) {
          bestModelBadge.textContent = `Best model: ${data.best_model}`;
        }
      });
  }
});
