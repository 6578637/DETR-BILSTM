<template>
  <div class="features-container">
    <!-- Navigation Bar -->
    <nav class="navbar">
      <div class="container">
        <div class="navbar-content">
          <div class="navbar-brand">
            <router-link to="/" class="brand-link">
              <span class="brand-icon">🚗</span>
              <span class="brand-text">交通事故智能判定系统</span>
            </router-link>
          </div>
          
          <div class="navbar-menu">
            <router-link to="/" class="nav-link">首页</router-link>
            <router-link to="/features" class="nav-link active">功能</router-link>
            <router-link to="/about" class="nav-link">关于</router-link>
          </div>
          
          <div class="navbar-actions">
            <template v-if="!isAuthenticated">
              <router-link to="/login" class="btn btn-outline">
                登录
              </router-link>
              <router-link to="/register" class="btn btn-primary">
                注册
              </router-link>
            </template>
            <template v-else>
              <el-dropdown @command="handleUserCommand">
                <span class="user-dropdown">
                  <el-avatar :size="32" :src="user?.avatar_url" class="user-avatar">
                    {{ user?.username?.charAt(0)?.toUpperCase() }}
                  </el-avatar>
                  <span class="user-name">{{ user?.username }}</span>
                  <el-icon class="el-icon--right">
                    <arrow-down />
                  </el-icon>
                </span>
                <template #dropdown>
                  <el-dropdown-menu>
                    <el-dropdown-item command="settings">
                      <el-icon><Setting /></el-icon>
                      设置
                    </el-dropdown-item>
                    <el-dropdown-item divided command="logout">
                      <el-icon><SwitchButton /></el-icon>
                      退出登录
                    </el-dropdown-item>
                  </el-dropdown-menu>
                </template>
              </el-dropdown>
            </template>
          </div>
        </div>
      </div>
    </nav>

    <!-- Main Content -->
    <main class="features-main">
      <div class="container">
        <!-- Page Header -->
        <div class="page-header">
          <h1 class="page-title">视频检测功能</h1>
          <p class="page-subtitle">
            上传交通事故视频，选择检测模型，系统将自动进行事故检测和分析
          </p>
        </div>

        <!-- Model Selection Section -->
        <div class="model-selection-section">
          <h2 class="section-title">选择检测模型</h2>
          <p class="section-subtitle">
            请从以下目标检测模型中选择一个，系统将使用该模型进行车辆检测
          </p>
          
          <div class="models-grid">
            <div 
              v-for="model in objectDetectionModels" 
              :key="model.id"
              class="model-card"
              :class="{ 'selected': selectedObjectDetectionModel === model.id }"
              @click="selectObjectDetectionModel(model.id)"
            >
              <div class="model-icon">
                <el-icon><Cpu /></el-icon>
              </div>
              <h3 class="model-name">{{ model.name }}</h3>
              <p class="model-description">{{ model.description }}</p>
              <div class="model-size">{{ model.size }}</div>
            </div>
          </div>
        </div>

        <!-- Accident Detection Model Section -->
        <div class="accident-model-section">
          <h2 class="section-title">交通事故判定模型</h2>
          <p class="section-subtitle">
            系统将使用以下模型进行交通事故判定和行为分析
          </p>
          
          <div class="fixed-model-card">
            <div class="model-icon">
              <el-icon><TrendCharts /></el-icon>
            </div>
            <div class="model-info">
              <h3 class="model-name">Best Bi-LSTM Model</h3>
              <p class="model-description">
                基于双向长短期记忆网络的交通事故判定模型，专门用于分析车辆行为并判定是否发生事故
              </p>
              <div class="model-size">623 KB</div>
            </div>
            <div class="model-status">
              <el-tag type="success" size="large">已加载</el-tag>
            </div>
          </div>
        </div>

        <!-- Video Upload Section -->
        <div class="video-upload-section">
          <h2 class="section-title">上传检测视频</h2>
          <p class="page-subtitle">
            请上传MP4格式的交通事故视频文件，系统将进行智能检测和分析
          </p>
          
          <div class="upload-area" @click="triggerFileInput">
            <div class="upload-content" v-if="!selectedVideo">
              <el-icon class="upload-icon"><Upload /></el-icon>
              <h3 class="upload-title">点击上传视频文件</h3>
              <p class="upload-description">
                支持MP4格式，最大文件大小100MB
              </p>
              <p class="upload-hint">
                或将文件拖拽到此处
              </p>
            </div>
            <div class="video-preview" v-else>
              <div class="video-info">
                <el-icon class="video-icon"><VideoCamera /></el-icon>
                <div class="video-details">
                  <h4 class="video-name">{{ selectedVideo.name }}</h4>
                  <p class="video-size">{{ formatFileSize(selectedVideo.size) }}</p>
                </div>
                <el-button 
                  type="danger" 
                  circle 
                  @click.stop="removeVideo"
                  class="remove-btn"
                >
                  <el-icon><Close /></el-icon>
                </el-button>
              </div>
              <div class="video-preview-player">
                <video 
                  v-if="videoPreviewUrl"
                  :src="videoPreviewUrl"
                  controls
                  preload="metadata"
                  class="preview-video"
                ></video>
              </div>
            </div>
            <input 
              type="file" 
              ref="fileInput"
              accept="video/mp4"
              @change="handleFileChange"
              class="file-input"
            />
          </div>
          
          <div class="upload-actions">
            <el-button 
              type="primary" 
              size="large" 
              :disabled="!canStartDetection"
              :loading="isProcessing"
              @click="startDetection"
              class="start-btn"
            >
              {{ isProcessing ? '处理中...' : '开始检测' }}
            </el-button>
          </div>
        </div>

        <!-- Processing Status Section -->
        <div class="processing-section" v-if="isProcessing">
          <h2 class="section-title">检测状态</h2>
          
          <div class="processing-content">
            <div class="processing-steps">
              <div class="step" :class="{ 'active': processingStep >= 1 }">
                <div class="step-number">1</div>
                <div class="step-info">
                  <h4 class="step-title">视频上传</h4>
                  <p class="step-description">上传视频到服务器</p>
                </div>
              </div>
              
              <div class="step" :class="{ 'active': processingStep >= 2 }">
                <div class="step-number">2</div>
                <div class="step-info">
                  <h4 class="step-title">目标检测</h4>
                  <p class="step-description">使用{{ selectedObjectDetectionModelName }}模型检测车辆</p>
                </div>
              </div>
              
              <div class="step" :class="{ 'active': processingStep >= 3 }">
                <div class="step-number">3</div>
                <div class="step-info">
                  <h4 class="step-title">行为分析</h4>
                  <p class="step-description">使用Bi-LSTM模型分析车辆行为</p>
                </div>
              </div>
              
              <div class="step" :class="{ 'active': processingStep >= 4 }">
                <div class="step-number">4</div>
                <div class="step-info">
                  <h4 class="step-title">生成结果</h4>
                  <p class="step-description">生成检测视频和报告</p>
                </div>
              </div>
            </div>
            
            <div class="processing-message">
              <el-icon class="loading-icon"><Loading /></el-icon>
              <p>正在处理视频，请稍候...</p>
            </div>
          </div>
        </div>

        <!-- Results Section -->
        <div class="results-section" v-if="detectionResult">
          <h2 class="section-title">检测结果</h2>
          
          <div class="results-content">
            <!-- Video Results -->
            <div class="video-results">
              <h3 class="results-subtitle">检测后视频</h3>
              
              <div class="result-video-container">
                <!-- Use base64 video data URL for playback -->
                <div class="video-player" v-if="detectionResult.videoDataUrl">
                  <div class="video-player-wrapper">
                    <video 
                      :src="detectionResult.videoDataUrl"
                      controls
                      class="result-video"
                      @error="handleVideoError"
                      ref="videoPlayer"
                      type="video/mp4"
                      preload="metadata"
                      playsinline
                      webkit-playsinline
                      crossorigin="anonymous"
                    ></video>
                    <div class="video-loading" v-if="videoLoading">
                      <el-icon class="loading-icon"><Loading /></el-icon>
                      <p>正在加载视频...</p>
                    </div>
                  </div>
                  <p class="video-info">检测后视频（使用流式播放）</p>
                  
                  <!-- Error message if video fails to play -->
                  <div class="video-error" v-if="videoPlaybackError">
                    <el-alert
                      title="视频播放失败"
                      :description="videoPlaybackError"
                      type="warning"
                      show-icon
                      :closable="false"
                    />
                    <p class="error-suggestion">
                      建议：<el-button type="text" @click="downloadProcessedVideo">下载视频</el-button>后使用本地播放器查看
                    </p>
                  </div>
                </div>
                
                <!-- Fallback message if no base64 data available -->
                <div class="no-video-message" v-else>
                  <el-alert
                    title="视频播放不可用"
                    description="检测后的视频无法直接播放，但可以下载查看"
                    type="info"
                    show-icon
                    :closable="false"
                  />
                </div>
                
                <!-- Download Button -->
                <div class="download-actions" v-if="detectionResult.downloadUrl">
                  <el-button 
                    type="primary" 
                    size="large"
                    @click="downloadProcessedVideo"
                    class="download-btn"
                  >
                    <el-icon><Download /></el-icon>
                    下载检测视频
                  </el-button>
                  
                  <!-- Test video playback button -->
                  <el-button 
                    type="success" 
                    size="large"
                    @click="testVideoPlayback"
                    class="test-btn"
                  >
                    <el-icon><VideoCamera /></el-icon>
                    测试视频播放
                  </el-button>
                  
                  <p class="download-hint">
                    文件名：{{ detectionResult.filename }}
                  </p>
                </div>
              </div>
            </div>
            
            <!-- Detection Stats -->
            <div class="detection-stats">
              <h3 class="results-subtitle">检测统计</h3>
              
              <div class="stats-grid">
                <div class="stat-card">
                  <div class="stat-icon">
                    <el-icon><VideoCamera /></el-icon>
                  </div>
                  <div class="stat-info">
                    <h4 class="stat-value">{{ detectionResult.detection_stats.total_frames }}</h4>
                    <p class="stat-label">总帧数</p>
                  </div>
                </div>
                
                <div class="stat-card">
                  <div class="stat-icon">
                    <el-icon><Aim /></el-icon>
                  </div>
                  <div class="stat-info">
                    <h4 class="stat-value">{{ detectionResult.detection_stats.total_detections }}</h4>
                    <p class="stat-label">总检测数</p>
                  </div>
                </div>
                
                <div class="stat-card">
                  <div class="stat-icon">
                    <el-icon><VideoCamera /></el-icon>
                  </div>
                  <div class="stat-info">
                    <h4 class="stat-value">{{ detectionResult.detection_stats.total_vehicles }}</h4>
                    <p class="stat-label">总车辆数</p>
                  </div>
                </div>
                
                <div class="stat-card">
                  <div class="stat-icon">
                    <el-icon><Clock /></el-icon>
                  </div>
                  <div class="stat-info">
                    <h4 class="stat-value">{{ detectionResult.detection_stats.video_info.fps }} FPS</h4>
                    <p class="stat-label">视频帧率</p>
                  </div>
                </div>
              </div>
            </div>
            
            <!-- Accident Detection Results -->
            <div class="accident-results" v-if="detectionResult.accident_detection">
              <h3 class="results-subtitle">事故检测结果</h3>
              
              <div class="accident-card" :class="{ 'has-accident': detectionResult.accident_detection.has_accident }">
                <div class="accident-status">
                  <el-icon class="status-icon" :class="{ 'accident': detectionResult.accident_detection.has_accident }">
                    {{ detectionResult.accident_detection.has_accident ? 'WarningFilled' : 'CircleCheck' }}
                  </el-icon>
                  <div class="status-info">
                    <h4 class="status-title">
                      {{ detectionResult.accident_detection.has_accident ? '检测到交通事故' : '未检测到交通事故' }}
                    </h4>
                    <p class="status-confidence">
                      置信度：{{ (detectionResult.accident_detection.confidence * 100).toFixed(2) }}%
                    </p>
                  </div>
                </div>
                
                <div class="accident-details" v-if="detectionResult.accident_detection.details && detectionResult.accident_detection.details.length > 0">
                  <h5 class="details-title">详细检测结果：</h5>
                  <div class="details-list">
                    <div 
                      v-for="(detail, index) in detectionResult.accident_detection.details" 
                      :key="index"
                      class="detail-item"
                    >
                      <span class="detail-track">车辆ID: {{ detail.track_id }}</span>
                      <el-tag 
                        :type="detail.is_accident ? 'danger' : 'success'"
                        size="small"
                      >
                        {{ detail.is_accident ? '事故' : '正常' }}
                      </el-tag>
                      <span class="detail-confidence">置信度: {{ (detail.confidence * 100).toFixed(2) }}%</span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
            
            <!-- Model Info -->
            <div class="model-info-results">
              <h3 class="results-subtitle">模型信息</h3>
              
              <div class="info-card">
                <div class="info-row">
                  <span class="info-label">目标检测模型：</span>
                  <span class="info-value">{{ detectionResult.model_used }}</span>
                </div>
                <div class="info-row">
                  <span class="info-label">检测时间：</span>
                  <span class="info-value">{{ detectionResult.timestamp }}</span>
                </div>
                <div class="info-row">
                  <span class="info-label">用户名：</span>
                  <span class="info-value">{{ detectionResult.username }}</span>
                </div>
                <div class="info-row">
                  <span class="info-label">视频信息：</span>
                  <span class="info-value">
                    {{ detectionResult.detection_stats.video_info.width }}×{{ detectionResult.detection_stats.video_info.height }}
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </main>

    <!-- Footer -->
    <footer class="footer">
      <div class="container">
        <div class="footer-content">
          <div class="footer-section">
            <h3 class="footer-title">交通事故智能判定系统</h3>
            <p class="footer-description">
              基于先进的深度学习技术，为交通事故判定提供智能解决方案
            </p>
          </div>
          
          <div class="footer-section">
            <h4 class="footer-subtitle">快速链接</h4>
            <ul class="footer-links">
              <li><router-link to="/">首页</router-link></li>
              <li><router-link to="/features">功能</router-link></li>
              <li><router-link to="/about">关于我们</router-link></li>
            </ul>
          </div>
          
          <div class="footer-section">
            <h4 class="footer-subtitle">技术支持</h4>
            <ul class="footer-links">
              <li><router-link to="/help">帮助中心</router-link></li>
              <li><router-link to="/docs">文档</router-link></li>
              <li><router-link to="/api">API接口</router-link></li>
              <li><router-link to="/status">系统状态</router-link></li>
            </ul>
          </div>
          
        </div>
        
        <div class="footer-bottom">
          <p>&copy; 2026 交通事故智能判定系统. 保留所有权利.</p>
        </div>
      </div>
    </footer>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { 
  User, Setting, SwitchButton, ArrowDown,
  Cpu, TrendCharts, Upload, VideoCamera,
  Close, Loading, Message, Phone, Location,
  Download, Aim, Clock, WarningFilled, CircleCheckFilled
} from '@element-plus/icons-vue'
import { useAuthStore } from '@/store/auth'
import { detectionApi, fileToBase64 } from '@/api'

const router = useRouter()
const authStore = useAuthStore()

const isAuthenticated = computed(() => authStore.isAuthenticated)
const user = computed(() => authStore.user)

// Model selection
const objectDetectionModels = ref([
  { id: 'DETRX.pt', name: 'DETR-X Model', description: '基于Transformer的目标检测模型，检测精度高', size: '114.6 MB' },
  { id: 'yolo11m.pt', name: 'YOLO 11M', description: 'YOLO系列中等规模模型，平衡精度和速度', size: '40.7 MB' },
  { id: 'yolo11n.pt', name: 'YOLO 11N', description: 'YOLO系列轻量级模型，检测速度快', size: '5.6 MB' },
  { id: 'yolo26n.pt', name: 'YOLO 26N', description: 'YOLO系列优化模型，适合实时检测', size: '5.5 MB' },
  { id: 'yolov8n.pt', name: 'YOLO v8N', description: 'YOLO最新版本，综合性能优秀', size: '6.5 MB' }
])

const selectedObjectDetectionModel = ref('yolo11n.pt')
const selectedObjectDetectionModelName = computed(() => {
  const model = objectDetectionModels.value.find(m => m.id === selectedObjectDetectionModel.value)
  return model ? model.name : ''
})

const selectObjectDetectionModel = (modelId) => {
  selectedObjectDetectionModel.value = modelId
}

// Video upload
const fileInput = ref(null)
const selectedVideo = ref(null)
const videoPreviewUrl = ref(null)

const triggerFileInput = () => {
  fileInput.value?.click()
}

const handleFileChange = (event) => {
  const file = event.target.files[0]
  if (!file) return
  
  // Check file type
  if (!file.type.includes('video/mp4')) {
    ElMessage.error('请上传MP4格式的视频文件')
    return
  }
  
  // Check file size (100MB limit)
  if (file.size > 100 * 1024 * 1024) {
    ElMessage.error('视频文件大小不能超过100MB')
    return
  }
  
  selectedVideo.value = file
  
  // Create preview URL
  if (videoPreviewUrl.value) {
    URL.revokeObjectURL(videoPreviewUrl.value)
  }
  videoPreviewUrl.value = URL.createObjectURL(file)
}

const removeVideo = () => {
  selectedVideo.value = null
  if (videoPreviewUrl.value) {
    URL.revokeObjectURL(videoPreviewUrl.value)
    videoPreviewUrl.value = null
  }
  if (fileInput.value) {
    fileInput.value.value = ''
  }
}

const formatFileSize = (bytes) => {
  if (bytes === 0) return '0 Bytes'
  const k = 1024
  const sizes = ['Bytes', 'KB', 'MB', 'GB']
  const i = Math.floor(Math.log(bytes) / Math.log(k))
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i]
}

// Processing state
const isProcessing = ref(false)
const processingStep = ref(0)
const detectionResult = ref(null)
const videoPlaybackError = ref(null)
const videoPlayer = ref(null)
const videoLoading = ref(false)

const canStartDetection = computed(() => {
  return selectedVideo.value && selectedObjectDetectionModel.value && !isProcessing.value
})

const startDetection = async () => {
  if (!canStartDetection.value) return
  
  isProcessing.value = true
  processingStep.value = 1
  detectionResult.value = null
  videoPlaybackError.value = null
  
  try {
    // Step 1: Convert video to base64
    ElMessage.success('正在准备视频...')
    const base64Video = await fileToBase64(selectedVideo.value)
    processingStep.value = 2
    
    // Step 2: Upload and start detection
    ElMessage.success('开始上传视频并检测...')
    const response = await detectionApi.detectAccidentBase64(
      base64Video,
      selectedObjectDetectionModel.value
    )
    processingStep.value = 3
    
    // Step 3: Process results
    ElMessage.success('分析检测结果...')
    console.log('Detection response:', response)
    
    // Check if response has result property
    if (!response || !response.result) {
      console.error('Invalid response structure:', response)
      throw new Error('服务器返回的数据格式不正确')
    }
    
    detectionResult.value = response.result
    console.log('Detection result:', detectionResult.value)
    
    // Process video data - always use streaming URL for better compatibility
    if (detectionResult.value.filename) {
      // Always use streaming URL for video playback (more reliable than base64)
      const baseUrl = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'
      detectionResult.value.videoDataUrl = baseUrl + `/api/v1/detection/stream/${detectionResult.value.filename}`
      
      // Also keep the original download URL
      detectionResult.value.downloadUrl = baseUrl + detectionResult.value.processed_video_url
      console.log('=== VIDEO DEBUG INFO ===')
      console.log('Video filename:', detectionResult.value.filename)
      console.log('Video streaming URL:', detectionResult.value.videoDataUrl)
      console.log('Download URL:', detectionResult.value.downloadUrl)
      console.log('Base URL:', baseUrl)
      console.log('Processed video URL from API:', detectionResult.value.processed_video_url)
      console.log('=== END DEBUG INFO ===')
      
      // Add a small delay to ensure video element is ready
      setTimeout(() => {
        if (videoPlayer.value && detectionResult.value.videoDataUrl) {
          console.log('Setting video source from streaming URL')
          console.log('Video player element:', videoPlayer.value)
          console.log('Video source URL:', detectionResult.value.videoDataUrl)
          
          // Test if the URL is accessible
          testVideoUrl(detectionResult.value.videoDataUrl)
          
          videoPlayer.value.src = detectionResult.value.videoDataUrl
          videoPlayer.value.load()
          
          // Add event listeners for debugging
          videoPlayer.value.addEventListener('loadedmetadata', () => {
            console.log('Video metadata loaded')
            console.log('Video duration:', videoPlayer.value.duration)
            console.log('Video width:', videoPlayer.value.videoWidth)
            console.log('Video height:', videoPlayer.value.videoHeight)
          })
          
          videoPlayer.value.addEventListener('error', (e) => {
            console.error('Video player error:', e)
            console.error('Video error code:', videoPlayer.value.error)
            console.error('Video networkState:', videoPlayer.value.networkState)
            console.error('Video readyState:', videoPlayer.value.readyState)
          })
          
          videoPlayer.value.addEventListener('canplay', () => {
            console.log('Video can play')
          })
          
          videoPlayer.value.addEventListener('stalled', () => {
            console.warn('Video playback stalled')
          })
        } else {
          console.error('Video player or URL not available')
          console.error('Video player:', videoPlayer.value)
          console.error('Video data URL:', detectionResult.value.videoDataUrl)
        }
      }, 100)
    }
    
    processingStep.value = 4
    
    // Step 4: Show completion
    ElMessage.success('检测完成！')
    
    // Reset processing state after showing results
    setTimeout(() => {
      isProcessing.value = false
      processingStep.value = 0
    }, 3000)
    
  } catch (error) {
    console.error('Detection error:', error)
    ElMessage.error('检测过程中出现错误: ' + (error.response?.data?.detail || error.message))
    isProcessing.value = false
    processingStep.value = 0
  }
}

const handleVideoError = (event) => {
  console.error('Video player error:', event)
  const video = event.target
  console.error('Video error code:', video.error)
  console.error('Video networkState:', video.networkState)
  console.error('Video readyState:', video.readyState)
  
  let errorMessage = '视频播放失败'
  
  if (video.error) {
    switch (video.error.code) {
      case MediaError.MEDIA_ERR_ABORTED:
        errorMessage = '视频播放被中止'
        break
      case MediaError.MEDIA_ERR_NETWORK:
        errorMessage = '网络错误导致视频加载失败'
        break
      case MediaError.MEDIA_ERR_DECODE:
        errorMessage = '视频解码错误，可能是编码格式不支持'
        break
      case MediaError.MEDIA_ERR_SRC_NOT_SUPPORTED:
        errorMessage = '视频格式不被浏览器支持'
        break
      default:
        errorMessage = '视频播放错误'
    }
    
    console.error('Video error message:', video.error.message)
  }
  
  videoPlaybackError.value = errorMessage + '。视频文件可以正常下载。'
  
  // Also show a user-friendly message
  ElMessage.warning({
    message: '视频播放失败，但可以正常下载',
    duration: 5000
  })
}

const handleUserCommand = (command) => {
  switch (command) {
    case 'settings':
      router.push('/settings')
      break
    case 'logout':
      handleLogout()
      break
  }
}

const downloadProcessedVideo = () => {
  if (detectionResult.value?.downloadUrl) {
    // Create a temporary link element
    const link = document.createElement('a')
    link.href = detectionResult.value.downloadUrl
    link.download = detectionResult.value.filename || 'processed_video.mp4'
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
    
    ElMessage.success('开始下载检测视频')
  } else {
    ElMessage.error('无法下载视频：下载链接无效')
  }
}

const handleLogout = async () => {
  try {
    await authStore.logout()
    ElMessage.success('已退出登录')
  } catch (error) {
    // Handle error
  }
}

const testVideoPlayback = () => {
  if (!detectionResult.value?.videoDataUrl) {
    ElMessage.error('没有可测试的视频URL')
    return
  }
  
  console.log('=== TEST VIDEO PLAYBACK ===')
  console.log('Video URL:', detectionResult.value.videoDataUrl)
  console.log('Download URL:', detectionResult.value.downloadUrl)
  console.log('Filename:', detectionResult.value.filename)
  
  // Test the video URL
  testVideoUrl(detectionResult.value.videoDataUrl)
  
  // Try to play the video directly
  if (videoPlayer.value) {
    console.log('Attempting to play video in player...')
    videoPlayer.value.src = detectionResult.value.videoDataUrl
    videoPlayer.value.load()
    videoPlayer.value.play().then(() => {
      console.log('Video playback started successfully')
      ElMessage.success('视频播放测试成功')
    }).catch(error => {
      console.error('Video play failed:', error)
      console.error('Error details:', error)
      ElMessage.error('视频播放失败: ' + error.message)
    })
  } else {
    console.error('Video player element not found')
    ElMessage.error('视频播放器元素未找到')
  }
}

// Helper function to combine base64 chunks
const combineBase64Chunks = (chunks) => {
  try {
    if (!chunks || chunks.length === 0) {
      console.error('No chunks to combine')
      return null
    }
    
    console.log(`Combining ${chunks.length} base64 chunks`)
    
    // Extract base64 data from each chunk
    const base64Parts = chunks.map(chunk => {
      // Each chunk.data is a data URL like "data:video/mp4;base64,{base64string}"
      if (chunk.data && chunk.data.includes(',')) {
        return chunk.data.split(',')[1]
      }
      return chunk.data || ''
    })
    
    // Combine all base64 parts
    const combinedBase64 = base64Parts.join('')
    
    // Create a data URL with the combined base64
    return `data:video/mp4;base64,${combinedBase64}`
  } catch (error) {
    console.error('Error combining base64 chunks:', error)
    return null
  }
}

  // Helper function to test if video URL is accessible
  const testVideoUrl = (url) => {
    console.log('Testing video URL accessibility:', url)
    
    // Try to fetch the video URL to see if it's accessible
    // Use GET with Range header for streaming API compatibility
    fetch(url, {
      method: 'GET',
      headers: {
        'Accept': 'video/mp4',
        'Range': 'bytes=0-100' // Request only first 100 bytes to test
      }
    })
    .then(response => {
      console.log('Video URL GET request response:')
      console.log('  Status:', response.status, response.statusText)
      console.log('  Headers:')
      response.headers.forEach((value, key) => {
        console.log(`    ${key}: ${value}`)
      })
      
      if (response.ok || response.status === 206) {
        console.log('Video URL is accessible (OK or Partial Content)')
        return response.arrayBuffer()
      } else {
        console.warn('Video URL returned non-OK status:', response.status)
        return null
      }
    })
    .then(data => {
      if (data) {
        console.log('Video URL test successful, received', data.byteLength, 'bytes')
      }
    })
    .catch(error => {
      console.error('Video URL test failed:', error)
      console.error('Error details:', error.message)
      
      // Try without Range header as fallback
      fetch(url, {
        method: 'GET',
        headers: {
          'Accept': 'video/mp4'
        }
      })
      .then(response => {
        console.log('Video URL GET (no Range) response status:', response.status)
        console.log('Video URL GET (no Range) response headers:')
        response.headers.forEach((value, key) => {
          console.log(`    ${key}: ${value}`)
        })
        return response.text()
      })
      .then(text => {
        console.log('Video URL GET response (first 500 chars):', text.substring(0, 500))
      })
      .catch(getError => {
        console.error('Video URL GET request also failed:', getError)
      })
    })
  }
</script>

<style lang="scss" scoped>
.features-container {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

// Navigation
.navbar {
  background: white;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.1);
  position: sticky;
  top: 0;
  z-index: 1000;
}

.navbar-content {
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: 64px;
}

.navbar-brand {
  .brand-link {
    display: flex;
    align-items: center;
    text-decoration: none;
    color: #303133;
    font-weight: 600;
    font-size: 18px;
    
    .brand-icon {
      font-size: 24px;
      margin-right: 8px;
    }
    
    .brand-text {
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      background-clip: text;
    }
  }
}

.navbar-menu {
  display: flex;
  gap: 32px;
  
  .nav-link {
    text-decoration: none;
    color: #606266;
    font-weight: 500;
    padding: 8px 0;
    position: relative;
    transition: color 0.3s;
    
    &:hover {
      color: #409eff;
    }
    
    &.active {
      color: #409eff;
      
      &::after {
        content: '';
        position: absolute;
        bottom: 0;
        left: 0;
        right: 0;
        height: 2px;
        background: #409eff;
        border-radius: 1px;
      }
    }
  }
}

.navbar-actions {
  display: flex;
  align-items: center;
  gap: 12px;
}

.btn {
  padding: 8px 20px;
  border-radius: 6px;
  font-weight: 500;
  text-decoration: none;
  transition: all 0.3s;
  border: 1px solid transparent;
  cursor: pointer;
  
  &-outline {
    color: #409eff;
    border-color: #409eff;
    background: transparent;
    
    &:hover {
      background: #409eff;
      color: white;
    }
  }
  
  &-primary {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    
    &:hover {
      opacity: 0.9;
      transform: translateY(-1px);
      box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
  }
}

.user-dropdown {
  display: flex;
  align-items: center;
  cursor: pointer;
  padding: 8px;
  border-radius: 6px;
  transition: background 0.3s;
  
  &:hover {
    background: #f5f7fa;
  }
  
  .user-avatar {
    margin-right: 8px;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  }
  
  .user-name {
    font-weight: 500;
    color: #303133;
  }
}

// Main content
.features-main {
  flex: 1;
  padding: 40px 0 80px;
}

.container {
  max-width: 1200px;
  margin: 0 auto;
  padding: 0 20px;
}

.page-header {
  text-align: center;
  margin-bottom: 60px;
}

.page-title {
  font-size: 36px;
  font-weight: 700;
  color: #303133;
  margin-bottom: 16px;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}

.page-subtitle {
  font-size: 18px;
  color: #606266;
  max-width: 600px;
  margin: 0 auto;
  line-height: 1.6;
}

.section-title {
  font-size: 28px;
  font-weight: 600;
  color: #303133;
  margin-bottom: 16px;
}

.section-subtitle {
  font-size: 16px;
  color: #909399;
  margin-bottom: 32px;
}

// Model selection
.model-selection-section {
  margin-bottom: 60px;
}

.models-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 24px;
}

.model-card {
  background: white;
  border: 2px solid #e4e7ed;
  border-radius: 12px;
  padding: 24px;
  text-align: center;
  cursor: pointer;
  transition: all 0.3s;
  
  &:hover {
    border-color: #409eff;
    transform: translateY(-4px);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.1);
  }
  
  &.selected {
    border-color: #409eff;
    background: #f0f7ff;
  }
}

.model-icon {
  width: 60px;
  height: 60px;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  margin: 0 auto 20px;
  
  .el-icon {
    font-size: 24px;
    color: white;
  }
}

.model-name {
  font-size: 18px;
  font-weight: 600;
  color: #303133;
  margin-bottom: 8px;
}

.model-description {
  font-size: 14px;
  color: #606266;
  margin-bottom: 12px;
  line-height: 1.5;
}

.model-size {
  font-size: 12px;
  color: #909399;
  font-weight: 500;
}

// Accident model section
.accident-model-section {
  margin-bottom: 60px;
}

.fixed-model-card {
  background: white;
  border: 2px solid #67c23a;
  border-radius: 12px;
  padding: 24px;
  display: flex;
  align-items: center;
  gap: 24px;
  max-width: 800px;
  margin: 0 auto;
}

.fixed-model-card .model-icon {
  flex-shrink: 0;
  margin: 0;
}

.model-info {
  flex: 1;
}

.model-status {
  flex-shrink: 0;
}

// Video upload section
.video-upload-section {
  margin-bottom: 60px;
}

.upload-area {
  background: #f9fafc;
  border: 2px dashed #dcdfe6;
  border-radius: 12px;
  padding: 40px;
  text-align: center;
  cursor: pointer;
  transition: all 0.3s;
  position: relative;
  margin-bottom: 32px;
  
  &:hover {
    border-color: #409eff;
    background: #f0f7ff;
  }
}

.upload-content {
  .upload-icon {
    font-size: 48px;
    color: #909399;
    margin-bottom: 16px;
  }
  
  .upload-title {
    font-size: 20px;
    font-weight: 600;
    color: #303133;
    margin-bottom: 8px;
  }
  
  .upload-description {
    font-size: 14px;
    color: #606266;
    margin-bottom: 4px;
  }
  
  .upload-hint {
    font-size: 12px;
    color: #909399;
  }
}

.video-preview {
  width: 100%;
}

.video-info {
  display: flex;
  align-items: center;
  gap: 16px;
  margin-bottom: 20px;
  padding: 16px;
  background: white;
  border-radius: 8px;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
}

.video-icon {
  font-size: 24px;
  color: #409eff;
}

.video-details {
  flex: 1;
  
  .video-name {
    font-size: 16px;
    font-weight: 600;
    color: #303133;
    margin-bottom: 4px;
  }
  
  .video-size {
    font-size: 14px;
    color: #909399;
  }
}

.remove-btn {
  flex-shrink: 0;
}

.video-preview-player {
  width: 100%;
  max-width: 600px;
  margin: 0 auto;
  
  .preview-video {
    width: 100%;
    border-radius: 8px;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
  }
}

.file-input {
  display: none;
}

.upload-actions {
  text-align: center;
}

.start-btn {
  min-width: 200px;
  height: 48px;
  font-size: 16px;
}

// Processing section
.processing-section {
  margin-top: 60px;
}

.processing-content {
  background: white;
  border-radius: 12px;
  padding: 40px;
  box-shadow: 0 4px 24px rgba(0, 0, 0, 0.1);
}

.processing-steps {
  display: flex;
  justify-content: space-between;
  position: relative;
  margin-bottom: 40px;
  
  &::before {
    content: '';
    position: absolute;
    top: 24px;
    left: 50px;
    right: 50px;
    height: 2px;
    background: #e4e7ed;
    z-index: 1;
  }
}

.step {
  display: flex;
  flex-direction: column;
  align-items: center;
  position: relative;
  z-index: 2;
  flex: 1;
  
  &.active {
    .step-number {
      background: #409eff;
      color: white;
    }
    
    .step-title {
      color: #409eff;
    }
  }
}

.step-number {
  width: 48px;
  height: 48px;
  background: #e4e7ed;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 18px;
  font-weight: 600;
  color: #909399;
  margin-bottom: 16px;
  transition: all 0.3s;
}

.step-info {
  text-align: center;
  
  .step-title {
    font-size: 16px;
    font-weight: 600;
    color: #909399;
    margin-bottom: 4px;
    transition: color 0.3s;
  }
  
  .step-description {
    font-size: 12px;
    color: #c0c4cc;
  }
}

.processing-message {
  text-align: center;
  
  .loading-icon {
    font-size: 48px;
    color: #409eff;
    margin-bottom: 16px;
    animation: spin 1s linear infinite;
  }
  
  p {
    font-size: 16px;
    color: #606266;
  }
}

@keyframes spin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}

/* Results section styles */
.results-section {
  margin-top: 60px;
  background: white;
  border-radius: 12px;
  padding: 40px;
  box-shadow: 0 4px 24px rgba(0, 0, 0, 0.1);
}

.results-content {
  display: flex;
  flex-direction: column;
  gap: 40px;
}

.results-subtitle {
  font-size: 20px;
  font-weight: 600;
  color: #303133;
  margin-bottom: 24px;
  padding-bottom: 12px;
  border-bottom: 2px solid #f0f7ff;
}

// Video results
.video-results {
  .result-video-container {
    display: flex;
    flex-direction: column;
    gap: 24px;
  }
  
  .video-player {
    width: 100%;
    max-width: 800px;
    margin: 0 auto;
    
    .result-video {
      width: 100%;
      border-radius: 8px;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
      background: #000;
    }
    
    .video-info {
      text-align: center;
      font-size: 14px;
      color: #909399;
      margin-top: 8px;
    }
  }
  
  .download-actions {
    text-align: center;
    
    .download-btn {
      min-width: 200px;
      height: 48px;
      font-size: 16px;
      
      .el-icon {
        margin-right: 8px;
      }
    }
    
    .download-hint {
      font-size: 14px;
      color: #606266;
      margin-top: 8px;
    }
  }
}

// Detection stats
.detection-stats {
  .stats-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 24px;
  }
  
  .stat-card {
    background: #f9fafc;
    border-radius: 12px;
    padding: 24px;
    display: flex;
    align-items: center;
    gap: 16px;
    transition: all 0.3s;
    
    &:hover {
      transform: translateY(-4px);
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.1);
      background: #f0f7ff;
    }
  }
  
  .stat-icon {
    width: 48px;
    height: 48px;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    
    .el-icon {
      font-size: 20px;
      color: white;
    }
  }
  
  .stat-info {
    flex: 1;
    
    .stat-value {
      font-size: 24px;
      font-weight: 700;
      color: #303133;
      margin-bottom: 4px;
    }
    
    .stat-label {
      font-size: 14px;
      color: #606266;
    }
  }
}

// Accident results
.accident-results {
  .accident-card {
    background: #f9fafc;
    border-radius: 12px;
    padding: 24px;
    border: 2px solid #67c23a;
    transition: all 0.3s;
    
    &.has-accident {
      border-color: #f56c6c;
      background: #fef0f0;
    }
  }
  
  .accident-status {
    display: flex;
    align-items: center;
    gap: 16px;
    margin-bottom: 20px;
    
    .status-icon {
      font-size: 32px;
      color: #67c23a;
      
      &.accident {
        color: #f56c6c;
      }
    }
    
    .status-info {
      flex: 1;
      
      .status-title {
        font-size: 18px;
        font-weight: 600;
        color: #303133;
        margin-bottom: 4px;
      }
      
      .status-confidence {
        font-size: 14px;
        color: #606266;
      }
    }
  }
  
  .accident-details {
    .details-title {
      font-size: 16px;
      font-weight: 600;
      color: #303133;
      margin-bottom: 12px;
    }
    
    .details-list {
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    
    .detail-item {
      display: flex;
      align-items: center;
      gap: 16px;
      padding: 12px;
      background: white;
      border-radius: 8px;
      box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
      
      .detail-track {
        flex: 1;
        font-size: 14px;
        color: #303133;
        font-weight: 500;
      }
      
      .detail-confidence {
        font-size: 14px;
        color: #606266;
      }
    }
  }
}

// Model info results
.model-info-results {
  .info-card {
    background: #f9fafc;
    border-radius: 12px;
    padding: 24px;
  }
  
  .info-row {
    display: flex;
    align-items: center;
    padding: 12px 0;
    border-bottom: 1px solid #e4e7ed;
    
    &:last-child {
      border-bottom: none;
    }
  }
  
  .info-label {
    flex: 0 0 120px;
    font-size: 14px;
    color: #606266;
    font-weight: 500;
  }
  
  .info-value {
    flex: 1;
    font-size: 14px;
    color: #303133;
    font-weight: 500;
  }
}

// Footer
.footer {
  background: #303133;
  color: white;
  padding: 60px 0 30px;
  margin-top: auto;
}

.footer-content {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
  gap: 40px;
  margin-bottom: 40px;
}

.footer-title {
  font-size: 20px;
  font-weight: 600;
  margin-bottom: 16px;
  color: white;
}

.footer-description {
  font-size: 14px;
  color: #909399;
  line-height: 1.6;
}

.footer-subtitle {
  font-size: 16px;
  font-weight: 600;
  margin-bottom: 16px;
  color: white;
}

.footer-links {
  list-style: none;
  padding: 0;
  margin: 0;
  
  li {
    margin-bottom: 12px;
    
    a {
      color: #909399;
      text-decoration: none;
      transition: color 0.3s;
      
      &:hover {
        color: #409eff;
      }
    }
  }
}

.footer-contact {
  list-style: none;
  padding: 0;
  margin: 0;
  
  li {
    display: flex;
    align-items: center;
    margin-bottom: 12px;
    color: #909399;
    
    .el-icon {
      margin-right: 8px;
      font-size: 16px;
    }
  }
}

.footer-bottom {
  text-align: center;
  padding-top: 30px;
  border-top: 1px solid #434343;
  
  p {
    color: #909399;
    font-size: 14px;
    margin: 0;
  }
}

// Responsive design
@media (max-width: 768px) {
  .navbar-content {
    flex-direction: column;
    height: auto;
    padding: 16px 0;
  }
  
  .navbar-menu {
    margin: 16px 0;
    gap: 16px;
  }
  
  .page-title {
    font-size: 28px;
  }
  
  .models-grid {
    grid-template-columns: 1fr;
  }
  
  .fixed-model-card {
    flex-direction: column;
    text-align: center;
    gap: 16px;
  }
  
  .processing-steps {
    flex-direction: column;
    gap: 32px;
    
    &::before {
      display: none;
    }
  }
  
  .step {
    flex-direction: row;
    text-align: left;
    gap: 16px;
  }
  
  .step-number {
    margin-bottom: 0;
  }
}
</style>
