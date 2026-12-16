import React from 'react';

interface GlassCardProps {
  children: React.ReactNode;
  className?: string;
  hoverable?: boolean;
  glow?: 'none' | 'purple' | 'blue' | 'cyan';
  onClick?: () => void;
}

const GLOW_CLASSES: Record<NonNullable<GlassCardProps['glow']>, string> = {
  none: '',
  purple: 'hover:border-[#8B5CF6]/45 hover:shadow-glow-primary',
  blue: 'hover:border-[#3B82F6]/45 hover:shadow-glow-secondary',
  cyan: 'hover:border-[#22D3EE]/45 hover:shadow-glow-accent',
};

export function GlassCard({
  children,
  className = '',
  hoverable = false,
  glow = 'none',
  onClick,
}: GlassCardProps) {
  return (
    <div
      onClick={onClick}
      className={`glass-card rounded-2xl ${hoverable ? 'glass-card-hover' : ''} ${
        GLOW_CLASSES[glow]
      } ${onClick ? 'cursor-pointer' : ''} ${className}`}
    >
      {children}
    </div>
  );
}
