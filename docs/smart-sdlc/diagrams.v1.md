# Approved design v1: diagrams (Mermaid)

## architecture

```mermaid
flowchart LR
  subgraph tier_client["Client Tier"]
    c_web(["Frontend Web App<br/>React, TypeScript, Vite, Tailwind CSS"])
  end
  subgraph tier_app["Application Tier"]
    c_api["API Gateway<br/>Python, FastAPI, Uvicorn"]
    c_inference["Inference Service<br/>Python, TensorFlow/PyTorch, FastAPI"]
  end
  subgraph tier_data["Data Tier"]
    c_db[("Audit Database<br/>PostgreSQL")]
  end
  c_web -->|"HTTPS/REST"| c_api
  c_api -->|"Internal HTTP"| c_inference
  c_api -->|"SQL/TCP"| c_db
```

## er

```mermaid
erDiagram
  User {
    uuid id PK
    string email UK
    string passwordHash
    boolean consentForModelTraining "Default false per NFR-7"
    datetime createdAt
    datetime updatedAt
  }
  ValidationLog {
    uuid id PK
    string fileName
    int fileSize "Size in bytes"
    string fileType "MIME type"
    text errorMessage
    datetime timestamp
    string clientIp
    uuid userId FK "Nullable if user not logged in"
  }
  ModelVersion {
    uuid id PK
    string version UK "e.g., v1.2.3"
    text description
    datetime deployedAt
    boolean isActive
    datetime createdAt
  }
  BenchmarkRun {
    uuid id PK
    uuid modelVersionId FK
    string datasetName "e.g., benchmark_10k"
    int totalImages
    int falsePositiveCount
    decimal falsePositiveRate "Computed as falsePositiveCount/totalImages"
    datetime runTimestamp
    boolean passedThreshold "True if falsePositiveRate < 0.05"
  }
  ConsentLog {
    uuid id PK
    uuid userId FK
    boolean consentGiven
    datetime timestamp
    string ipAddress
  }
  User ||--o{ ValidationLog : "logs"
  User ||--o{ ConsentLog : "records"
  ModelVersion ||--o{ BenchmarkRun : "generates"
```

## class

```mermaid
classDiagram
  class User {
    <<entity>>
    -String id
    -String email
    -String passwordHash
    -Boolean consentForModelTraining
    -DateTime createdAt
    -DateTime updatedAt
    +register(email: string, password: string) User
    +verifyPassword(password: string) Boolean
  }
  class ValidationLog {
    <<entity>>
    -String id
    -String fileName
    -Integer fileSize
    -String fileType
    -String errorMessage
    -DateTime timestamp
    -String clientIp
    -String userId
  }
  class ModelVersion {
    <<entity>>
    -String id
    -String version
    -String description
    -DateTime deployedAt
    -Boolean isActive
    -DateTime createdAt
  }
  class BenchmarkRun {
    <<entity>>
    -String id
    -String modelVersionId
    -String datasetName
    -Integer totalImages
    -Integer falsePositiveCount
    -Float falsePositiveRate
    -DateTime runTimestamp
    -Boolean passedThreshold
  }
  class ConsentLog {
    <<entity>>
    -String id
    -String userId
    -Boolean consentGiven
    -DateTime timestamp
    -String ipAddress
  }
  class AuthController {
    <<controller>>
    +register(email: string, password: string) User
    +login(email: string, password: string) string
  }
  class AuthService {
    <<service>>
    +createUser(email: string, passwordHash: string) User
    +findByEmail(email: string) User
    +generateToken(userId: string) string
  }
  class ImageController {
    <<controller>>
    +upload(file: UploadFile, userId: string) ImageUploadResponse
    +deleteImage(imageId: string, userId: string) Boolean
  }
  class ImageService {
    <<service>>
    +validateAndStore(file: UploadFile, userId: string) ImageMetadata
    +removeImage(imageId: string) Boolean
    +logValidationFailure(fileName: string, fileSize: int, fileType: string, error: string, clientIp: string, userId: string) ValidationLog
  }
  class DetectionController {
    <<controller>>
    +analyze(imageId: string, userId: string) DetectionResult
  }
  class DetectionService {
    <<service>>
    +runInference(imagePath: string, modelVersion: ModelVersion) InferenceOutput
    +generateHeatmap(imagePath: string, anomalyMap: Float[][]) string
    +formatExplanation(classification: string, confidence: float, heatmapRegions: Region[]) string
  }
  class ModelController {
    <<controller>>
    +getActiveVersion() ModelVersion
  }
  class ModelService {
    <<service>>
    +getActiveModel() ModelVersion
    +loadModel(version: string) Model
  }
  class ConsentController {
    <<controller>>
    +recordConsent(userId: string, consentGiven: boolean, ipAddress: string) ConsentLog
  }
  class ConsentService {
    <<service>>
    +saveConsent(userId: string, consentGiven: boolean, ipAddress: string) ConsentLog
  }
  class ValidationLogController {
    <<controller>>
    +listLogs(limit: int, offset: int) ValidationLog[]
  }
  class ValidationLogService {
    <<service>>
    +findAll(limit: int, offset: int) ValidationLog[]
  }
  class BenchmarkController {
    <<controller>>
    +runBenchmark(modelVersionId: string, datasetName: string) BenchmarkRun
    +listRuns(limit: int, offset: int) BenchmarkRun[]
  }
  class BenchmarkService {
    <<service>>
    +executeBenchmark(modelVersionId: string, datasetName: string) BenchmarkRun
    +getRuns(limit: int, offset: int) BenchmarkRun[]
  }
  AuthController ..> AuthService : uses
  AuthService ..> User : manages
  ImageController ..> ImageService : uses
  ImageService ..> ValidationLog : logs validation failures
  DetectionController ..> DetectionService : uses
  DetectionService ..> ModelVersion : uses active model
  ModelController ..> ModelService : uses
  ModelService ..> ModelVersion : manages
  ConsentController ..> ConsentService : uses
  ConsentService ..> ConsentLog : records
  ConsentService ..> User : updates consent flag
  ValidationLogController ..> ValidationLogService : uses
  ValidationLogService ..> ValidationLog : queries
  BenchmarkController ..> BenchmarkService : uses
  BenchmarkService ..> BenchmarkRun : creates and queries
  BenchmarkService ..> ModelVersion : benchmarks
```

## useCase

```mermaid
flowchart LR
  actor_User(("User"))
  actor_Device_Camera(("Device Camera"))
  subgraph sys["Deepfake Image Detector"]
    direction TB
    uc_UC_1(["UC-1: Upload Image"])
    uc_UC_2(["UC-2: Capture Image via Camera"])
    uc_UC_3(["UC-3: Initiate Deepfake Analysis"])
    uc_UC_4(["UC-4: Display Classification Result with Confidence"])
    uc_UC_5(["UC-5: Display Heatmap and Explanation"])
    uc_UC_6(["UC-6: Manage History"])
    uc_UC_7(["UC-7: Clear Current Image"])
    uc_UC_8(["UC-8: Validate File"])
    uc_UC_9(["UC-9: Handle Errors"])
    uc_UC_10(["UC-10: Ensure Accessibility Compliance"])
    uc_UC_11(["UC-11: Secure Data Transmission"])
    uc_UC_12(["UC-12: Cross-browser Responsive Functionality"])
  end
  actor_User --- uc_UC_1
  actor_User --- uc_UC_2
  actor_Device_Camera --- uc_UC_2
  actor_User --- uc_UC_3
  uc_UC_3 -.->|"«include»"| uc_UC_4
  uc_UC_3 -.->|"«include»"| uc_UC_5
  actor_User --- uc_UC_4
  actor_User --- uc_UC_5
  actor_User --- uc_UC_6
  actor_User --- uc_UC_7
  actor_User --- uc_UC_8
  actor_User --- uc_UC_9
  actor_User --- uc_UC_10
  actor_User --- uc_UC_11
  actor_User --- uc_UC_12
  classDef actorNode fill:#e8f0fe,stroke:#185fa5,color:#0f2040
  class actor_User,actor_Device_Camera actorNode
```

## activity

```mermaid
flowchart TD
  s_s1(("Start"))
  s_s2("User chooses image source (upload or camera)")
  s_s3("System obtains image (upload or camera capture)")
  s_s4("System validates image format and size")
  s_s5{"Validation passed?"}
  s_s6("System displays image preview")
  s_s7("User clicks #quot;Check Image#quot;")
  s_s8("System shows processing indicator")
  s_s9("System performs deepfake analysis")
  s_s10("System shows validation error message")
  s_s11("System classifies image and computes confidence")
  s_s12{"Confidence #gt;= 60%?"}
  s_s13("Display classification with confidence and heatmap")
  s_s14("Display #quot;Result Unclear#quot; with confidence and heatmap")
  s_s15((("End")))
  s_s1 --> s_s2
  s_s2 --> s_s3
  s_s3 --> s_s4
  s_s4 --> s_s5
  s_s5 -->|"Yes"| s_s6
  s_s5 -->|"No"| s_s10
  s_s6 --> s_s7
  s_s7 --> s_s8
  s_s8 --> s_s9
  s_s9 --> s_s11
  s_s10 --> s_s14
  s_s11 --> s_s12
  s_s12 -->|"Yes"| s_s13
  s_s12 -->|"No"| s_s14
  s_s13 --> s_s15
  s_s14 --> s_s15
  classDef terminal fill:#0f2040,stroke:#0f2040,color:#ffffff
  class s_s1,s_s15 terminal
```

## dfd0

```mermaid
flowchart LR
  p0(("0<br/>Deepfake Image Detector"))
  e_User["User"]
  e_Device_Camera["Device Camera"]
  e_User -->|"Image File (Upload), Analysis Request, Delete Entry Request, Clear History Request"| p0
  p0 -->|"Image Preview, Processing Indicator, Classification Result, Confidence Score, Heatmap Overlay, Explanation, History List, Error Messages"| e_User
  e_Device_Camera -->|"Captured Image"| p0
  p0 -->|"Camera Access Request"| e_Device_Camera
  classDef process fill:#e8f0fe,stroke:#185fa5,color:#0f2040
  class p0 process
```

## dfd1

```mermaid
flowchart LR
  p1(("1.0<br/>Image Acquisition"))
  p2(("2.0<br/>Image Validation"))
  p3(("3.0<br/>Deepfake Analysis"))
  p4(("4.0<br/>Result Presentation"))
  p5(("5.0<br/>History Management"))
  p6(("6.0<br/>Security & Compliance"))
  d1[("D1: Local History Store")]
  d2[("D2: Temporary Image Buffer")]
  e_User["User"]
  e_Device_Camera["Device Camera"]
  e_User -->|"Image File (Upload)"| p1
  e_Device_Camera -->|"Captured Image"| p1
  p1 -->|"Raw Image Data"| d2
  p1 -->|"Image Preview"| e_User
  p2 -->|"Read Raw Image Data"| d2
  p2 -->|"Validated Image"| p3
  p2 -->|"Validation Error"| e_User
  p3 -->|"Analysis Result (classification, confidence, heatmap data)"| p4
  p4 -->|"Classification Result, Confidence Score, Heatmap Overlay, Explanation"| e_User
  p4 -->|"Analysis Record"| p5
  p5 -->|"History Entry"| d1
  p5 -->|"History List"| e_User
  e_User -->|"Delete Entry Request, Clear History Request"| p5
  e_User -->|"Encrypted Image Data (TLS 1.3)"| p6
  p6 -->|"Encrypted Analysis Response"| e_User
  classDef process fill:#e8f0fe,stroke:#185fa5,color:#0f2040
  class p1,p2,p3,p4,p5,p6 process
```

## deployment

```mermaid
flowchart TB
  subgraph n_client["User Browser «device»"]
    n_client__web["Frontend Web App (React, TypeScript, Vite, Tailwind CSS)"]
  end
  subgraph n_api_server["API Gateway Server «container»"]
    n_api_server__api["API Gateway (Python, FastAPI, Uvicorn)"]
  end
  subgraph n_inference_server["Inference Service Cluster «container»"]
    n_inference_server__inference["Inference Service (Python, TensorFlow/PyTorch, FastAPI)"]
  end
  subgraph n_db_server["PostgreSQL Database «database»"]
    n_db_server__db["Audit Database (PostgreSQL)"]
  end
  n_client -->|"HTTPS"| n_api_server
  n_api_server -->|"HTTPS"| n_inference_server
  n_api_server -->|"TCP 5432"| n_db_server
  n_inference_server -->|"TCP 5432"| n_db_server
```

## FR-1 Image Upload

```mermaid
sequenceDiagram
  autonumber
  actor P1 as User
  participant P2 as Web App
  participant P3 as API Gateway
  participant P4 as ValidationLog (DB)
  P1->>P2: selects image file (JPEG/PNG/WebP ≤10MB)
  P2-->>P1: displays image preview
  P2-)P3: POST /validate-upload (file metadata)
  P3-)P4: INSERT validation record (file type, size, timestamp)
  P4-->>P3: ack
  P3-->>P2: validation success
  P2-->>P1: shows upload confirmed
```

## FR-2 Camera Capture

```mermaid
sequenceDiagram
  autonumber
  actor P1 as User
  participant P2 as Web App
  participant P3 as API Gateway
  participant P4 as ConsentLog (DB)
  P1->>P2: clicks camera button
  P2->>P1: requests camera permission
  P1-->>P2: grants permission
  P2-->>P1: captures and displays image
  P2-)P3: POST /log-consent (consent details)
  P3-)P4: INSERT consent record (user, timestamp, granted)
  P4-->>P3: ack
  P3-->>P2: consent logged
```

## FR-3 Detection Processing - Check Image

```mermaid
sequenceDiagram
  autonumber
  actor P1 as User
  participant P2 as Web App
  participant P3 as API Gateway
  participant P4 as Inference Service
  P1->>P2: clicks 'Check Image' button
  P2-->>P1: shows animated processing indicator
  P2-)P3: POST /analyze (image data)
  P3-)P4: forward analysis request
  P4-->>P3: analysis result (category, confidence, heatmap)
  P3-->>P2: returns classification & confidence
  P2-->>P1: hides indicator, displays result with heatmap
```

## FR-4 Detection Processing - Classification

```mermaid
sequenceDiagram
  autonumber
  actor P1 as User
  participant P2 as Web App
  participant P3 as API Gateway
  participant P4 as Inference Service
  participant P5 as ModelVersion (DB)
  P1->>P2: initiates analysis
  P2-)P3: sends image for classification
  P3->>P5: GET current model version
  P5-->>P3: returns model metadata (version, thresholds)
  P3-)P4: classify with model vX
  P4-->>P3: returns category (Likely Real/AI-Generated/Edited/Unclear) & confidence
  P3-->>P2: delivers classification result
  P2-->>P1: displays category & confidence score
```

