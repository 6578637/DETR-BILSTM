<template>
  <div class="about-container">
    <!-- Navigation Bar (same as Home.vue) -->
    <nav class="navbar">
      <div class="container">
        <div class="navbar-content">
          <div class="navbar-brand">
            <router-link to="/" class="brand-link">
              <span class="brand-icon">🚗</span>
              <span class="brand-text">基于Transform的目标跟踪与违规检测系统</span>
            </router-link>
          </div>
          
          <div class="navbar-menu">
            <router-link to="/" class="nav-link">首页</router-link>
            <router-link to="/features" class="nav-link">功能</router-link>
            <router-link to="/about" class="nav-link active">关于</router-link>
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
    <main class="about-main">
      <div class="container">
        <!-- Hero Section -->
        <section class="about-hero">
          <h1 class="hero-title">关于我们的模型</h1>
          <p class="hero-description">
            基于先进的深度学习技术，我们开发了多种目标检测和跟踪模型，用于交通事故的智能判定。
            以下是我们的核心模型介绍和性能分析。
          </p>
        </section>

        <!-- Model Introduction Section -->
        <section class="model-intro-section">
          <h2 class="section-title">核心模型介绍</h2>
          <p class="section-subtitle">我们采用多种先进的深度学习模型，确保检测的准确性和实时性</p>
          
          <div class="model-cards">
            <div class="model-card">
              <div class="model-icon">
                <el-icon><Cpu /></el-icon>
              </div>
              <h3 class="model-name">DETR (Detection Transformer)</h3>
              <p class="model-description">
                基于Transformer架构的端到端目标检测模型，无需复杂的后处理步骤，
                直接输出检测结果，具有优秀的检测精度和稳定性。
              </p>
              <div class="model-stats">
                <div class="stat">
                  <span class="stat-value">86.1%</span>
                  <span class="stat-label">mAP50</span>
                </div>
                <div class="stat">
                  <span class="stat-value">83.67%</span>
                  <span class="stat-label">计数准确率</span>
                </div>
              </div>
            </div>
            
            <div class="model-card">
              <div class="model-icon">
                <el-icon><DataAnalysis /></el-icon>
              </div>
              <h3 class="model-name">YOLO系列</h3>
              <p class="model-description">
                实时目标检测的经典模型，包括YOLOv9、YOLOX等变体，
                在速度和精度之间取得了良好的平衡，适合实时应用场景。
              </p>
              <div class="model-stats">
                <div class="stat">
                  <span class="stat-value">78.94%</span>
                  <span class="stat-label">最佳准确率</span>
                </div>
                <div class="stat">
                  <span class="stat-value">实时</span>
                  <span class="stat-label">检测速度</span>
                </div>
              </div>
            </div>
            
            <div class="model-card">
              <div class="model-icon">
                <el-icon><Connection /></el-icon>
              </div>
              <h3 class="model-name">BiLSTM (双向长短期记忆网络)</h3>
              <p class="model-description">
                用于时序行为分析的循环神经网络，能够捕捉时间序列中的长期依赖关系，
                准确判定车辆行为的异常和事故类型。
              </p>
              <div class="model-stats">
                <div class="stat">
                  <span class="stat-value">92%</span>
                  <span class="stat-label">行为识别准确率</span>
                </div>
                <div class="stat">
                  <span class="stat-value">时序</span>
                  <span class="stat-label">分析能力</span>
                </div>
              </div>
            </div>
          </div>
        </section>

        <!-- Performance Analysis Section -->
        <section class="performance-section">
          <h2 class="section-title">模型性能分析</h2>
          <p class="section-subtitle">基于大量实验数据的模型评估和对比分析</p>
          
          <div class="performance-content">
            <!-- Detection-Tracking Performance -->
            <div class="performance-card">
              <h3 class="performance-title">检测-跟踪组合性能对比</h3>
              <p class="performance-description">
                我们测试了多种检测器和跟踪器的组合，RT-DETR R101 + ByteTrack组合取得了最高的计数准确率（83.67%）。
                投票机制的引入进一步提升了所有组合的准确率。
              </p>
              <div class="performance-image">
                <img src="/pictures/model_performance_1.png" alt="检测-跟踪组合性能对比" class="model-image">
                <p class="image-caption">图1: 不同检测器+跟踪器组合的计数准确率对比</p>
              </div>
              <div class="key-findings">
                <h4>关键发现：</h4>
                <ul>
                  <li><strong>最佳组合：</strong>RT-DETR R101 + ByteTrack + 投票机制</li>
                  <li><strong>跟踪器对比：</strong>ByteTrack consistently优于SORT</li>
                  <li><strong>投票机制：</strong>平均提升准确率0.5-1.37%</li>
                </ul>
              </div>
            </div>
            
            <!-- Training Process -->
            <div class="performance-card">
              <h3 class="performance-title">模型训练过程监控</h3>
              <p class="performance-description">
                模型训练过程中，损失函数稳步下降，各项性能指标显著提升，
                表明模型得到了充分且良好的训练。
              </p>
              <div class="performance-image">
                <img src="/pictures/model_performance_2.png" alt="模型训练过程监控" class="model-image">
                <p class="image-caption">图2: 训练过程中的损失函数和评估指标变化</p>
              </div>
              <div class="key-findings">
                <h4>训练成果：</h4>
                <ul>
                  <li><strong>mAP50：</strong>从0.4提升至0.85，性能翻倍</li>
                  <li><strong>损失函数：</strong>平稳下降，无过拟合现象</li>
                  <li><strong>训练轮次：</strong>40轮达到最优性能</li>
                </ul>
              </div>
            </div>
            
            <!-- Category Performance -->
            <div class="performance-card">
              <h3 class="performance-title">各类别检测性能详细评估</h3>
              <p class="performance-description">
                在包含5896张图片、47118个实例的验证集上进行测试，
                模型在大多数常见交通目标上表现出色，整体mAP50达到0.861。
              </p>
              <div class="performance-image">
                <img src="/pictures/model_performance_3.png" alt="各类别检测性能详细评估" class="model-image">
                <p class="image-caption">图3: 不同类别目标的检测性能评估</p>
              </div>
              <div class="key-findings">
                <h4>性能亮点：</h4>
                <ul>
                  <li><strong>整体性能：</strong>mAP50达到0.861，表现优秀</li>
                  <li><strong>优势类别：</strong>卡车、特种车辆等mAP接近0.97</li>
                  <li><strong>挑战：</strong>小样本类别和行人检测有待提升</li>
                </ul>
              </div>
            </div>
            
            <!-- Qualitative Comparison -->
            <div class="performance-card">
              <h3 class="performance-title">实际视频帧检测对比</h3>
              <p class="performance-description">
                在连续视频帧上的定性对比显示，RT-DETR模型在时序稳定性上优于YOLOv9，
                能够持续、稳定地检测目标。
              </p>
              <div class="performance-image">
                <img src="/pictures/model_performance_4.png" alt="实际视频帧检测对比" class="model-image">
                <p class="image-caption">图4: 不同模型在连续视频帧上的检测效果对比</p>
              </div>
              <div class="key-findings">
                <h4>视觉验证：</h4>
                <ul>
                  <li><strong>检测稳定性：</strong>RT-DETR在相邻帧中检测更稳定</li>
                  <li><strong>边界框质量：</strong>预测框紧密贴合物体</li>
                  <li><strong>困难样本：</strong>在边缘和远处目标上表现更鲁棒</li>
                </ul>
              </div>
            </div>
          </div>
        </section>

        <!-- Technical Architecture -->
        <section class="architecture-section">
          <h2 class="section-title">技术架构</h2>
          <p class="section-subtitle">我们的系统采用分层架构，确保高效稳定的运行</p>
          
          <div class="architecture-diagram">
            <div class="architecture-layer">
              <div class="layer-header">
                <h3>前端展示层</h3>
                <span class="layer-number">01</span>
              </div>
              <p>Vue.js + Element Plus构建的用户界面，提供视频上传、结果展示、报告生成等功能</p>
            </div>
            
            <div class="architecture-layer">
              <div class="layer-header">
                <h3>API服务层</h3>
                <span class="layer-number">02</span>
              </div>
              <p>FastAPI构建的RESTful API，处理用户请求、视频处理、模型调用等业务逻辑</p>
            </div>
            
            <div class="architecture-layer">
              <div class="layer-header">
                <h3>模型推理层</h3>
                <span class="layer-number">03</span>
              </div>
              <p>PyTorch实现的深度学习模型，包括DETR、YOLO、BiLSTM等，进行目标检测和行为分析</p>
            </div>
            
            <div class="architecture-layer">
              <div class="layer-header">
                <h3>数据存储层</h3>
                <span class="layer-number">04</span>
              </div>
              <p>MySQL数据库存储用户信息、检测记录，文件系统存储视频文件和检测结果</p>
            </div>
          </div>
        </section>

        <!-- Conclusion -->
        <section class="conclusion-section">
          <div class="conclusion-card">
            <h2 class="conclusion-title">总结</h2>
            <p class="conclusion-text">
              基于大量的实验验证和性能分析，我们的系统采用了最优的技术方案：
              <strong>RT-DETR R101检测器 + ByteTrack跟踪器 + 投票后处理机制</strong>。
              这一组合在视频多目标计数任务中达到了83.67%的最佳准确率，同时保持了良好的实时性能。
            </p>
            <p class="conclusion-text">
              系统不仅具备强大的目标检测能力，还能通过BiLSTM模型进行时序行为分析，
              准确判定交通事故类型和严重程度，为交通安全管理提供智能化的解决方案。
            </p>
            <div class="conclusion-actions">
              <router-link to="/dashboard" class="btn btn-primary" v-if="isAuthenticated">
                开始使用
              </router-link>
              <router-link to="/register" class="btn btn-primary" v-else>
                立即注册
              </router-link>
              <router-link to="/features" class="btn btn-outline">
                了解更多功能
              </router-link>
            </div>
          </div>
        </section>
      </div>
    </main>

    <!-- Footer (same as Home.vue) -->
    <footer class="footer">
      <div class="container">
        <div class="footer-content">
          <div class="footer-section">
            <h3 class="footer-title">基于Transform的目标跟踪与违规检测系统</h3>
            <p class="footer-description">
              基于先进的深度学习技术，为目标跟踪和违规检测提供智能解决方案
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
          <p>&copy; 2026 基于Transform的目标跟踪与违规检测系统. 保留所有权利.</p>
        </div>
      </div>
    </footer>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { 
  User, Setting, SwitchButton, Cpu, 
  DataAnalysis, Connection, Message, 
  Phone, Location, ArrowDown
} from '@element-plus/icons-vue'
import { useAuthStore } from '@/store/auth'

const router = useRouter()
const authStore = useAuthStore()

const isAuthenticated = computed(() => authStore.isAuthenticated)
const user = computed(() => authStore.user)

const handleUserCommand = async (command) => {
  switch (command) {
    case 'settings':
      router.push('/settings')
      break
    case 'logout':
      await handleLogout()
      break
  }
}

const handleLogout = async () => {
  try {
    await ElMessageBox.confirm(
      '确定要退出登录吗？',
      '提示',
      {
        confirmButtonText: '确定',
        cancelButtonText: '取消',
        type: 'warning'
      }
    )
    
    await authStore.logout()
    ElMessage.success('已退出登录')
  } catch (error) {
    // User cancelled
  }
}
</script>

<style lang="scss" scoped>
.about-container {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

// Navigation (same as Home.vue)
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
  
  &-large {
    padding: 12px 32px;
    font-size: 16px;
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

// Main content styles
.about-main {
  flex: 1;
  padding: 40px 0;
}

.about-hero {
  text-align: center;
  margin-bottom: 60px;
  
  .hero-title {
    font-size: 48px;
    font-weight: 700;
    margin-bottom: 20px;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
  }
  
  .hero-description {
    font-size: 18px;
    color: #606266;
    line-height: 1.6;
    max-width: 800px;
    margin: 0 auto;
  }
}

.section-title {
  font-size: 36px;
  font-weight: 600;
  color: #303133;
  margin-bottom: 16px;
  text-align: center;
}

.section-subtitle {
  font-size: 18px;
  color: #909399;
  text-align: center;
  margin-bottom: 60px;
}

// Model Introduction
.model-intro-section {
  margin-bottom: 80px;
}

.model-cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 32px;
}

.model-card {
  background: white;
  border-radius: 12px;
  padding: 32px;
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
  transition: transform 0.3s, box-shadow 0.3s;
  
  &:hover {
    transform: translateY(-8px);
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.12);
  }
}

.model-icon {
  width: 64px;
  height: 64px;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 24px;
  
  .el-icon {
    font-size: 28px;
    color: white;
  }
}

.model-name {
  font-size: 20px;
  font-weight: 600;
  color: #303133;
  margin-bottom: 16px;
}

.model-description {
  font-size: 14px;
  color: #606266;
  line-height: 1.6;
  margin-bottom: 24px;
}

.model-stats {
  display: flex;
  gap: 24px;
  border-top: 1px solid #f0f0f0;
  padding-top: 20px;
}

.stat {
  text-align: center;
  flex: 1;
  
  .stat-value {
    display: block;
    font-size: 24px;
    font-weight: 700;
    color: #667eea;
    margin-bottom: 4px;
  }
  
  .stat-label {
    font-size: 12px;
    color: #909399;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }
}

// Performance Analysis
.performance-section {
  margin-bottom: 80px;
}

.performance-content {
  display: flex;
  flex-direction: column;
  gap: 60px;
}

.performance-card {
  background: white;
  border-radius: 12px;
  padding: 40px;
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
}

.performance-title {
  font-size: 24px;
  font-weight: 600;
  color: #303133;
  margin-bottom: 16px;
}

.performance-description {
  font-size: 16px;
  color: #606266;
  line-height: 1.6;
  margin-bottom: 32px;
}

.performance-image {
  margin: 32px 0;
  text-align: center;
  
  .model-image {
    max-width: 100%;
    height: auto;
    border-radius: 8px;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
  }
  
  .image-caption {
    font-size: 14px;
    color: #909399;
    margin-top: 12px;
    font-style: italic;
  }
}

.key-findings {
  background: #f9fafc;
  border-radius: 8px;
  padding: 24px;
  margin-top: 32px;
  
  h4 {
    font-size: 18px;
    font-weight: 600;
    color: #303133;
    margin-bottom: 16px;
  }
  
  ul {
    list-style: none;
    padding: 0;
    
    li {
      font-size: 14px;
      color: #606266;
      line-height: 1.6;
      margin-bottom: 8px;
      padding-left: 20px;
      position: relative;
      
      &::before {
        content: '•';
        position: absolute;
        left: 0;
        color: #667eea;
        font-weight: bold;
      }
    }
  }
}

// Architecture Section
.architecture-section {
  margin-bottom: 80px;
}

.architecture-diagram {
  display: flex;
  flex-direction: column;
  gap: 24px;
  max-width: 800px;
  margin: 0 auto;
}

.architecture-layer {
  background: white;
  border-radius: 12px;
  padding: 32px;
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
  border-left: 4px solid #667eea;
  
  .layer-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 16px;
    
    h3 {
      font-size: 20px;
      font-weight: 600;
      color: #303133;
      margin: 0;
    }
    
    .layer-number {
      width: 40px;
      height: 40px;
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      color: white;
      border-radius: 50%;
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: 600;
    }
  }
  
  p {
    font-size: 14px;
    color: #606266;
    line-height: 1.6;
    margin: 0;
  }
}

// Conclusion Section
.conclusion-section {
  margin-bottom: 80px;
}

.conclusion-card {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  border-radius: 16px;
  padding: 60px;
  color: white;
  text-align: center;
}

.conclusion-title {
  font-size: 36px;
  font-weight: 700;
  margin-bottom: 24px;
}

.conclusion-text {
  font-size: 18px;
  line-height: 1.6;
  margin-bottom: 24px;
  opacity: 0.9;
  
  strong {
    color: white;
    font-weight: 700;
  }
}

.conclusion-actions {
  display: flex;
  justify-content: center;
  gap: 16px;
  margin-top: 40px;
  
  .btn-primary {
    background: white;
    color: #667eea;
    
    &:hover {
      background: rgba(255, 255, 255, 0.9);
    }
  }
  
  .btn-outline {
    background: transparent;
    color: white;
    border-color: white;
    
    &:hover {
      background: white;
      color: #667eea;
    }
  }
}

// Footer (same as Home.vue)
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
    flex-wrap: wrap;
    justify-content: center;
  }
  
  .hero-title {
    font-size: 32px;
  }
  
  .model-cards {
    grid-template-columns: 1fr;
  }
  
  .performance-card {
    padding: 24px;
  }
  
  .conclusion-card {
    padding: 40px 24px;
  }
  
  .conclusion-actions {
    flex-direction: column;
    align-items: center;
  }
  
  .architecture-layer {
    padding: 24px;
  }
}
</style>
