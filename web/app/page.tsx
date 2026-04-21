'use client';

import { useState, useRef } from 'react';

interface PredictionResult {
  label: string;
  confidence: number;
  riskLevel: string;
}

const RISK_INFO: Record<string, { color: string; bg: string; description: string }> = {
  'Actinic Keratoses': {
    color: 'text-amber-700',
    bg: 'bg-amber-50 border-amber-200',
    description: 'Precancerous lesion - recommend monitoring'
  },
  'Basal Cell Carcinoma': {
    color: 'text-red-700',
    bg: 'bg-red-50 border-red-200',
    description: 'Most common skin cancer - usually treatable'
  },
  'Benign Keratosis': {
    color: 'text-green-700',
    bg: 'bg-green-50 border-green-200',
    description: 'Non-cancerous growth'
  },
  'Dermatofibroma': {
    color: 'text-green-700',
    bg: 'bg-green-50 border-green-200',
    description: 'Non-cancerous skin lesion'
  },
  'Melanoma': {
    color: 'text-red-800',
    bg: 'bg-red-100 border-red-300',
    description: 'Most serious skin cancer - seek medical attention'
  },
  'Melanocytic Nevi': {
    color: 'text-green-700',
    bg: 'bg-green-50 border-green-200',
    description: 'Common mole - usually harmless'
  },
  'Vascular Lesions': {
    color: 'text-purple-700',
    bg: 'bg-purple-50 border-purple-200',
    description: 'Blood vessel-related lesions'
  }
};

export default function Home() {
  const [selectedImage, setSelectedImage] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleImageSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      const reader = new FileReader();
      reader.onload = (e) => {
        setSelectedImage(e.target?.result as string);
        setResult(null);
        setError(null);
      };
      reader.readAsDataURL(file);
    }
  };

  const handleAnalyze = async () => {
    if (!selectedImage) return;
    
    setIsAnalyzing(true);
    setError(null);
    
    try {
      const formData = new FormData();
      const blob = await fetch(selectedImage).then(r => r.blob());
      const file = new File([blob], 'image.jpg', { type: 'image/jpeg' });
      formData.append('file', file);
      
      const response = await await fetch('/api/predict', {
        method: 'POST',
        body: formData,
      });
      
      if (!response.ok) {
        throw new Error('Analysis failed');
      }
      
      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError('Failed to analyze image. Please try again.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
      const reader = new FileReader();
      reader.onload = (e) => {
        setSelectedImage(e.target?.result as string);
        setResult(null);
        setError(null);
      };
      reader.readAsDataURL(file);
    }
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
  };

  const riskInfo = result ? RISK_INFO[result.label] : null;

  return (
    <div className="min-h-screen bg-gradient-to-b from-zinc-50 to-white">
      <header className="bg-white border-b border-zinc-200 px-6 py-4">
        <div className="max-w-4xl mx-auto">
          <h1 className="text-2xl font-bold text-zinc-900">Skin Cancer Classifier</h1>
          <p className="text-sm text-zinc-500">AI-powered skin lesion analysis</p>
        </div>
      </header>

      <main className="max-w-4xl mx-auto px-6 py-8">
        <div className="bg-white rounded-xl shadow-sm border border-zinc-200 p-6 mb-6">
          <div 
            className={`border-2 border-dashed rounded-lg p-8 text-center transition-colors ${
              selectedImage ? 'border-zinc-300 bg-zinc-50' : 'border-zinc-300 hover:border-zinc-400'
            }`}
            onDrop={handleDrop}
            onDragOver={handleDragOver}
          >
            {selectedImage ? (
              <div className="relative">
                <img 
                  src={selectedImage} 
                  alt="Selected" 
                  className="max-h-80 mx-auto rounded-lg object-contain"
                />
                <button
                  onClick={() => {
                    setSelectedImage(null);
                    setResult(null);
                    if (fileInputRef.current) fileInputRef.current.value = '';
                  }}
                  className="absolute top-2 right-2 bg-white rounded-full p-1 shadow-md hover:bg-zinc-100"
                >
                  <svg className="w-5 h-5 text-zinc-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                  </svg>
                </button>
              </div>
            ) : (
              <div className="py-8">
                <svg className="w-16 h-16 mx-auto text-zinc-400 mb-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
                </svg>
                <p className="text-zinc-600 mb-2">Drag and drop an image here, or</p>
                <button
                  onClick={() => fileInputRef.current?.click()}
                  className="px-4 py-2 bg-zinc-900 text-white rounded-lg hover:bg-zinc-800 transition-colors"
                >
                  Choose File
                </button>
              </div>
            )}
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleImageSelect}
              className="hidden"
            />
          </div>

          {selectedImage && (
            <button
              onClick={handleAnalyze}
              disabled={isAnalyzing}
              className="w-full mt-4 px-4 py-3 bg-emerald-600 text-white rounded-lg font-medium hover:bg-emerald-700 disabled:bg-emerald-300 disabled:cursor-not-allowed transition-colors flex items-center justify-center gap-2"
            >
              {isAnalyzing ? (
                <>
                  <svg className="animate-spin w-5 h-5" fill="none" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                  </svg>
                  Analyzing...
                </>
              ) : (
                'Analyze Image'
              )}
            </button>
          )}
        </div>

        {error && (
          <div className="bg-red-50 border border-red-200 rounded-lg p-4 text-red-700">
            {error}
          </div>
        )}

        {result && riskInfo && (
          <div className="bg-white rounded-xl shadow-sm border border-zinc-200 overflow-hidden">
            <div className={`p-6 border-b ${riskInfo.bg}`}>
              <div className="flex items-center justify-between mb-2">
                <h2 className="text-xl font-semibold">{result.label}</h2>
                <span className={`px-3 py-1 rounded-full text-sm font-medium ${riskInfo.color} ${riskInfo.bg}`}>
                  {result.riskLevel}
                </span>
              </div>
              <p className="text-zinc-600">{riskInfo.description}</p>
            </div>
            <div className="p-6">
              <p className="text-sm text-zinc-500 mb-3">Confidence</p>
              <div className="w-full bg-zinc-100 rounded-full h-4 overflow-hidden">
                <div 
                  className="h-full bg-emerald-600 rounded-full transition-all duration-500"
                  style={{ width: `${result.confidence * 100}%` }}
                />
              </div>
              <p className="text-right text-zinc-600 mt-1">{(result.confidence * 100).toFixed(1)}%</p>
            </div>
            <div className="px-6 pb-6">
              <p className="text-xs text-zinc-400">
                Disclaimer: This is not medical advice. Please consult a healthcare professional for diagnosis.
              </p>
            </div>
          </div>
        )}

        <div className="mt-8 text-center text-sm text-zinc-500">
          <p>Supported conditions: Actinic Keratoses, Basal Cell Carcinoma, Benign Keratosis, Dermatofibroma, Melanoma, Melanocytic Nevi, Vascular Lesions</p>
        </div>
      </main>
    </div>
  );
}